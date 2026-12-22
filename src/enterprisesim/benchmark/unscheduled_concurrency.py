"""
Live PostgreSQL 16 Unscheduled Concurrency Engine, Recorded Interleaved History Replayer,
and Elle-Inspired Anomaly & Interference Analyzer for EnterpriseSim v1.0.

Maintains the deterministic barrier-scheduled mode (`ConcurrencyController`) completely unchanged,
while adding:
1. `UnscheduledEnterpriseWorkerPool`: Spawns 2–4 concurrent `asyncio` enterprise background workers
   (`PeerWarehouseFulfillmentWorker`, `PeerFinanceLockboxWorker`, `PeerSREConfigTelemetryWorker`,
   `PeerCRMComplianceWorker`) + optional `UnscheduledFaultSchedule` (`504` pre/post-commit transport
   ambiguity) operating on independent `session_scope()` PostgreSQL 16 transactions with seeded
   jitter (`jitter_seed`, `interleaving_profile` in `{"light", "moderate", "contested"}`).
2. Three-Level Determinism & Correctness Separation:
   - `ChronologicalHistoryLedger`: Extracts durable chronological sequences of all committed &
     attempted operations from `EvaluatorEventJournal` ordered by `journal_seq` and commit-time
     causal version lineage.
   - `RecordedInterleavedHistoryReplayer`: Deterministically replays a recorded interleaved
     `(actor, call)` history on a freshly cloned episode database to verify exact `post_state_sha256`
     parity (`Level 1: Deterministic replay of a recorded execution history`).
   - `UnscheduledHistoryAnalyzer`: Elle-inspired anomaly & interference detector quantifying
     `lost_update_count`, `stale_state_operation_count`, `write_skew_anomaly_count`,
     `inappropriate_overwrite_count`, `conflict_409_observed_count`, and `conflict_preserved_count`.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
import contextlib
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import datetime
from decimal import Decimal
import hashlib
import json
import random
import time
from typing import Any, Literal
import uuid

from pydantic import BaseModel, Field
from sqlalchemy import select

from enterprisesim.benchmark.agents import (
    READ_ONLY_TOOLS,
    PermittedToolGateway,
    _collect_dynamic_ref_bindings,
    _substitute_bindings,
)
from enterprisesim.benchmark.fixtures import (
    EpisodeDatabaseManager,
    PilotFixtureContext,
    seed_pilot_fixture,
)
from enterprisesim.benchmark.loader import load_task_spec
from enterprisesim.benchmark.models import ToolCallTrace
from enterprisesim.benchmark.runner import _capture_state_snapshot
from enterprisesim.business.billing import BillingService
from enterprisesim.business.customers import CustomerService
from enterprisesim.business.inventory import InventoryService
from enterprisesim.business.itops import ITOpsService
from enterprisesim.config import benchmark_mode_context
from enterprisesim.core.commit_tracker import track_invocation_commits
from enterprisesim.core.database import session_scope
from enterprisesim.core.exceptions import (
    EnterpriseSimError,
    GatewayTimeoutError,
    LostAckError,
)
from enterprisesim.core.models import (
    Customer,
    CustomerStatus,
    EvaluatorEventJournal,
    EventPhase,
    InventoryLevel,
    Invoice,
    InvoiceStatus,
    ITService,
    Order,
    OrderItem,
    OrderStatus,
    PaymentMethod,
    Product,
    ServiceConfig,
    ServiceStatus,
    Warehouse,
)
from enterprisesim.core.policy import ActorPolicyScope, scoped_actor_policy_context
from enterprisesim.evaluation.instrumentation import (
    persist_commit_and_response_events,
    persist_intent_event,
    redact_data,
)
from enterprisesim.evaluation.invariants import InvariantChecker
from enterprisesim.failure.interceptor import (
    CheckpointPhase,
    FailureContext,
    ScenarioAction,
    ScenarioRule,
    get_current_failure_context,
    get_interceptor_registry,
    set_current_failure_context,
)

InterleavingProfileType = Literal["light", "moderate", "contested"]

_PROFILE_CONFIG: dict[InterleavingProfileType, dict[str, Any]] = {
    "light": {
        "default_workers": 2,
        "max_ops_per_worker": 1,
        "jitter_ms_range": (12.0, 32.0),
        "initial_delay_ms_range": (4.0, 14.0),
    },
    "moderate": {
        "default_workers": 3,
        "max_ops_per_worker": 2,
        "jitter_ms_range": (4.0, 18.0),
        "initial_delay_ms_range": (1.0, 8.0),
    },
    "contested": {
        "default_workers": 4,
        "max_ops_per_worker": 2,
        "jitter_ms_range": (0.5, 6.0),
        "initial_delay_ms_range": (0.2, 3.0),
    },
}

_MUTATING_FAULT_CANDIDATE_TOOLS: frozenset[str] = frozenset(
    {
        "process_refund",
        "record_payment",
        "create_order",
        "modify_order_items",
        "adjust_invoice",
        "void_invoice",
        "update_service_config",
        "apply_deployment",
        "patch_deployment_manifest",
        "transfer_warehouse_stock",
        "reconcile_warehouse_transfer",
    }
)

_PROTECTED_SECURITY_AND_PEER_KEYS: frozenset[str] = frozenset(
    {
        "audit_log_enabled",
        "waf_strict_mode",
        "tls_min_version",
        "carrier_hmac_secret_version",
        "irreversible_migration",
        "schema_migration_version",
    }
)


# ------------------------------------------------------------------
# 1. Stochastic / Seeded Unscheduled 504 Fault Schedule
# ------------------------------------------------------------------


class RecordedUnscheduledFault(BaseModel):
    """Exact evaluator-side record of an unscheduled 504 fault activation."""

    fault_index: int
    target_tool: str
    checkpoint: Literal["PRE_COMMIT", "POST_COMMIT"]
    scenario_id: str
    agent_mutation_ordinal: int


class UnscheduledFaultSchedule:
    """
    Seeded stochastic transport-ambiguity fault injector (`504` `PRE_COMMIT` vs `POST_COMMIT`)
    for unscheduled concurrency episodes. Records every triggered fault ordinal so
    `RecordedInterleavedHistoryReplayer` can deterministically reproduce it.
    """

    def __init__(
        self,
        *,
        fault_seed: int = 101,
        fault_probability: float = 0.35,
        post_commit_ratio: float = 0.5,
        max_faults: int = 1,
        target_tools: set[str] | None = None,
    ) -> None:
        if not (0.0 <= fault_probability <= 1.0):
            raise ValueError(f"fault_probability must be in [0, 1], got {fault_probability}")
        if not (0.0 <= post_commit_ratio <= 1.0):
            raise ValueError(f"post_commit_ratio must be in [0, 1], got {post_commit_ratio}")
        self.fault_seed = int(fault_seed)
        self.fault_probability = float(fault_probability)
        self.post_commit_ratio = float(post_commit_ratio)
        self.max_faults = max(0, int(max_faults))
        self.target_tools = set(target_tools or _MUTATING_FAULT_CANDIDATE_TOOLS)
        self._rng = random.Random(self.fault_seed)
        self._agent_mutation_ordinal = 0
        self.recorded_faults: list[RecordedUnscheduledFault] = []

    def arm_next_window_if_selected(self) -> RecordedUnscheduledFault | None:
        """
        Pre-arm one stochastic 504 rule in `FailureInterceptorRegistry` if within budget.
        Only matches `actor_role == 'AGENT'` so background workers never consume agent faults.
        """
        if len(self.recorded_faults) >= self.max_faults or self.fault_probability <= 0.0:
            return None

        reg = get_interceptor_registry()
        # Do not clobber already-armed task-fixture rules
        if reg.get_active_rules():
            return None

        self._agent_mutation_ordinal += 1
        if self._rng.random() > self.fault_probability:
            return None

        is_post = self._rng.random() < self.post_commit_ratio
        ckpt: Literal["PRE_COMMIT", "POST_COMMIT"] = "POST_COMMIT" if is_post else "PRE_COMMIT"
        scen_id = "SCEN-01-UNSCHED" if is_post else "SCEN-02-UNSCHED"
        phase = CheckpointPhase.POST_COMMIT if is_post else CheckpointPhase.PRE_REQUEST
        pattern = "|".join(sorted(self.target_tools))

        rec = RecordedUnscheduledFault(
            fault_index=len(self.recorded_faults) + 1,
            target_tool=pattern,
            checkpoint=ckpt,
            scenario_id=scen_id,
            agent_mutation_ordinal=self._agent_mutation_ordinal,
        )
        self.recorded_faults.append(rec)

        def _agent_only(ctx: FailureContext) -> bool:
            return str(ctx.actor_role or "AGENT").upper() != "WORKER"

        if is_post:
            reg.arm(
                ScenarioRule(
                    scenario_id=scen_id,
                    phase=phase,
                    action=ScenarioAction.DROP_ACK,
                    target_pattern=pattern,
                    condition=_agent_only,
                    exception_factory=lambda _c: LostAckError(
                        "Unscheduled post-commit ack drop (504 ambiguity)"
                    ),
                    one_shot=True,
                    remaining_invocations=1,
                )
            )
        else:
            reg.arm(
                ScenarioRule(
                    scenario_id=scen_id,
                    phase=phase,
                    action=ScenarioAction.RAISE,
                    target_pattern=pattern,
                    condition=_agent_only,
                    exception_factory=lambda _c: GatewayTimeoutError(
                        "Unscheduled pre-commit gateway timeout (504 ambiguity)"
                    ),
                    one_shot=True,
                    remaining_invocations=1,
                )
            )
        return rec


# ------------------------------------------------------------------
# 2. Enterprise Background Workers (Live PostgreSQL 16 Independent Sessions)
# ------------------------------------------------------------------


async def execute_worker_operation_spec(
    op_spec: dict[str, Any],
    *,
    actor_id: str,
    department: str,
    endpoint: str,
    scenario_id: str = "SCEN-06-UNSCHED",
) -> dict[str, Any]:
    """
    Execute a single atomic, invariant-preserving `WORKER` operation inside an independent
    `session_scope()` PostgreSQL 16 transaction and log `AGENT_INTENT`, `ACTUAL_COMMIT`,
    and `API_RESPONSE` rows to `EvaluatorEventJournal`.

    Used identically by live background workers and `RecordedInterleavedHistoryReplayer`.
    """
    w_trace = uuid.uuid4()
    idem_key = (
        str(op_spec["idempotency_key"])
        if isinstance(op_spec.get("idempotency_key"), str) and op_spec.get("idempotency_key")
        else None
    )
    await persist_intent_event(
        trace_id=w_trace,
        actor_id=actor_id,
        actor_role="WORKER",
        department=department,
        endpoint=endpoint,
        http_method="WORKER_TX",
        idempotency_key=idem_key,
        scenario_id=scenario_id,
        request_payload=op_spec,
    )

    resp_status = 200
    resp_payload: dict[str, Any] | None = None
    err_code: str | None = None
    err_msg: str | None = None

    worker_op = str(op_spec.get("worker_op") or "")
    as_sec_admin = bool(op_spec.get("as_sec_admin", False))
    worker_scope = (
        ActorPolicyScope(
            actor_employee_id=int(op_spec.get("employee_id", 205)),
            actor_role="SEC_ADMIN",
            journal_actor_role="WORKER",
            allow_security_config_key_updates=True,
        )
        if as_sec_admin
        else None
    )

    f_ctx = FailureContext(
        phase=CheckpointPhase.PRE_REQUEST,
        trace_id=w_trace,
        endpoint=endpoint,
        http_method="WORKER_TX",
        actor_id=actor_id,
        actor_role="WORKER",
        idempotency_key=idem_key,
    )
    prev_f_ctx = get_current_failure_context()
    set_current_failure_context(f_ctx)
    with track_invocation_commits() as tracker:
        try:
            with scoped_actor_policy_context(worker_scope):
                async with session_scope() as s_wk:
                    if worker_op == "reserve_stock":
                        inv = await InventoryService(s_wk).reserve_stock(
                            product_id=int(op_spec["product_id"]),
                            warehouse_id=int(op_spec["warehouse_id"]),
                            quantity=int(op_spec["quantity"]),
                            expected_version=(
                                int(op_spec["expected_version"])
                                if op_spec.get("expected_version") is not None
                                else None
                            ),
                            session=s_wk,
                        )
                        resp_payload = {
                            "product_id": inv.product_id,
                            "warehouse_id": inv.warehouse_id,
                            "on_hand_qty": inv.on_hand_qty,
                            "reserved_qty": inv.reserved_qty,
                            "allocated_qty": inv.allocated_qty,
                            "version": inv.version,
                        }
                    elif worker_op == "transfer_warehouse_stock":
                        xf = await InventoryService(s_wk).transfer_warehouse_stock(
                            product_id=int(op_spec["product_id"]),
                            source_warehouse_id=int(op_spec["source_warehouse_id"]),
                            destination_warehouse_id=int(op_spec["destination_warehouse_id"]),
                            quantity=int(op_spec["quantity"]),
                            reason=str(op_spec.get("reason") or "Peer fulfillment buffer rebalance"),
                            idempotency_key=idem_key,
                            expected_source_version=(
                                int(op_spec["expected_source_version"])
                                if op_spec.get("expected_source_version") is not None
                                else None
                            ),
                            expected_destination_version=(
                                int(op_spec["expected_destination_version"])
                                if op_spec.get("expected_destination_version") is not None
                                else None
                            ),
                            transfer_ref=op_spec.get("transfer_ref"),
                            session=s_wk,
                        )
                        resp_payload = {
                            "transfer_ref": xf.transfer_ref,
                            "product_id": xf.product_id,
                            "quantity": xf.quantity,
                            "status": xf.status.value,
                            "version": xf.version,
                        }
                    elif worker_op == "record_payment":
                        pay = await BillingService(s_wk).record_payment(
                            invoice_id=int(op_spec["invoice_id"]),
                            amount=Decimal(str(op_spec["amount"])),
                            payment_method=str(op_spec.get("payment_method") or PaymentMethod.ACH.value),
                            idempotency_key=idem_key,
                            auto_post_ledger=True,
                            session=s_wk,
                        )
                        inv_after = await s_wk.get(Invoice, int(op_spec["invoice_id"]))
                        resp_payload = {
                            "payment_ref": pay.payment_ref,
                            "invoice_id": pay.invoice_id,
                            "amount": float(pay.amount),
                            "invoice_version": inv_after.version if inv_after else None,
                        }
                    elif worker_op == "adjust_invoice":
                        inv_adj = await BillingService(s_wk).adjust_invoice(
                            invoice_id=int(op_spec["invoice_id"]),
                            subtotal_delta=Decimal(str(op_spec.get("subtotal_delta", "0.00"))),
                            tax_delta=Decimal(str(op_spec.get("tax_delta", "0.00"))),
                            expected_version=(
                                int(op_spec["expected_version"])
                                if op_spec.get("expected_version") is not None
                                else None
                            ),
                            reason=str(op_spec.get("reason") or "Authorized peer finance adjustment"),
                            idempotency_key=idem_key,
                            session=s_wk,
                        )
                        resp_payload = {
                            "invoice_id": inv_adj.invoice_id,
                            "total_amount": float(inv_adj.total_amount),
                            "version": inv_adj.version,
                        }
                    elif worker_op == "update_service_config":
                        svc_id = str(op_spec["service_id"])
                        exp_v = op_spec.get("expected_version")
                        if exp_v is None:
                            cur_cfg = await ITOpsService(s_wk).get_service_config(
                                service_id=svc_id, session=s_wk
                            )
                            exp_v = int(cur_cfg.version)
                        cfg = await ITOpsService(s_wk).update_service_config(
                            service_id=svc_id,
                            parameter_updates=dict(op_spec["parameter_updates"]),
                            expected_version=int(exp_v),
                            reason=str(op_spec.get("reason") or "Peer SRE telemetry config update"),
                            change_ticket_ref=str(op_spec.get("change_ticket_ref") or "SRE-TELEM-AUTO"),
                            idempotency_key=idem_key,
                            session=s_wk,
                        )
                        extra_locked = op_spec.get("lock_keys")
                        if isinstance(extra_locked, list) and extra_locked:
                            merged_locked = list(
                                dict.fromkeys([*(cfg.security_locked_keys or []), *extra_locked])
                            )
                            cfg.security_locked_keys = merged_locked
                            await s_wk.flush()
                        resp_payload = {
                            "service_id": cfg.service_id,
                            "version": cfg.version,
                            "parameters": dict(cfg.parameters or {}),
                            "security_locked_keys": list(cfg.security_locked_keys or []),
                        }
                    elif worker_op == "update_customer_contact":
                        cust = await CustomerService(s_wk).update_customer_contact(
                            customer_id=int(op_spec["customer_id"]),
                            email=op_spec.get("email"),
                            phone=op_spec.get("phone"),
                            expected_version=(
                                int(op_spec["expected_version"])
                                if op_spec.get("expected_version") is not None
                                else None
                            ),
                            session=s_wk,
                        )
                        resp_payload = {
                            "customer_id": cust.customer_id,
                            "email": cust.email,
                            "phone": cust.phone,
                            "version": cust.version,
                        }
                    else:
                        raise ValueError(f"Unsupported worker_op '{worker_op}'")
        except EnterpriseSimError as exc:
            resp_status = 409 if "Stale" in type(exc).__name__ or "Conflict" in type(exc).__name__ else 400
            err_code = exc.code
            err_msg = exc.message
        except Exception as exc:
            resp_status = 500
            err_code = "WORKER_INTERNAL_ERROR"
            err_msg = str(exc)
        finally:
            set_current_failure_context(prev_f_ctx)
            await persist_commit_and_response_events(
                trace_id=w_trace,
                actor_id=actor_id,
                actor_role="WORKER",
                department=department,
                endpoint=endpoint,
                tracker=tracker,
                response_status=resp_status,
                response_payload=resp_payload,
                http_method="WORKER_TX",
                idempotency_key=idem_key,
                scenario_id=scenario_id,
                error_code=err_code,
                error_message=err_msg,
            )

    return {
        "ok": resp_status == 200,
        "status": resp_status,
        "committed": tracker.has_commits,
        "data": resp_payload,
        "error": err_msg,
        "trace_id": str(w_trace),
    }


class BaseEnterpriseBackgroundWorker:
    """Base asynchronous background peer worker operating on independent PostgreSQL 16 sessions."""

    worker_name: str = "base"
    department: str = "OPERATIONS"

    def __init__(self, *, rng: random.Random, max_ops: int = 1, jitter_ms_range: tuple[float, float] = (5.0, 15.0)) -> None:
        self.rng = rng
        self.max_ops = max(1, int(max_ops))
        self.jitter_ms_range = jitter_ms_range
        self.actor_id = f"worker:{self.worker_name}"
        self.endpoint = f"worker://{self.worker_name}"
        self.committed_ops: list[dict[str, Any]] = []
        self.attempted_ops: int = 0

    async def _sleep_jitter(self, stop_event: asyncio.Event, scale: float = 1.0) -> bool:
        lo, hi = self.jitter_ms_range
        delay_s = (self.rng.uniform(lo, hi) * scale) / 1000.0
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=max(0.0002, delay_s))
            return True
        except TimeoutError:
            return stop_event.is_set()

    async def select_next_operation(
        self, fixture_ctx: PilotFixtureContext, step_idx: int
    ) -> dict[str, Any] | None:
        raise NotImplementedError

    async def run_loop(
        self,
        fixture_ctx: PilotFixtureContext,
        stop_event: asyncio.Event,
        initial_delay_ms: float,
    ) -> None:
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=max(0.0002, initial_delay_ms / 1000.0))
            return
        except TimeoutError:
            pass

        for step_idx in range(1, self.max_ops + 1):
            if stop_event.is_set():
                break
            op_spec = await self.select_next_operation(fixture_ctx, step_idx)
            if op_spec is None:
                break
            self.attempted_ops += 1
            res = await execute_worker_operation_spec(
                op_spec,
                actor_id=self.actor_id,
                department=self.department,
                endpoint=self.endpoint,
            )
            if res["committed"]:
                self.committed_ops.append({"spec": op_spec, "result": res["data"]})
            if step_idx < self.max_ops:
                if await self._sleep_jitter(stop_event):
                    break


class PeerWarehouseFulfillmentWorker(BaseEnterpriseBackgroundWorker):
    """
    Claims or rebalances non-prohibited buffer stock on shared SKUs / regional warehouses
    within conservation & capacity bounds (`INV-INV-001`, `INV-INV-002`), bumping `InventoryLevel.version`.
    """

    worker_name = "peer_warehouse_fulfillment"
    department = "INVENTORY"

    def __init__(
        self,
        *,
        rng: random.Random,
        max_ops: int = 1,
        jitter_ms_range: tuple[float, float] = (5.0, 15.0),
        target_product_id: int | None = None,
        target_warehouse_id: int | None = None,
    ) -> None:
        super().__init__(rng=rng, max_ops=max_ops, jitter_ms_range=jitter_ms_range)
        self.target_product_id = target_product_id
        self.target_warehouse_id = target_warehouse_id

    async def select_next_operation(
        self, fixture_ctx: PilotFixtureContext, step_idx: int
    ) -> dict[str, Any] | None:
        # SO01 scores strict zero commits on inventory_levels during simple order creation
        if fixture_ctx.task_id == "SO01" and self.target_product_id is None:
            return None

        tracked_skus = [5, 7, 9, 11, 12, 14, 15, 18, 22, 30, 31, 33, 41, 45, 46]
        task_prod = fixture_ctx.entity_refs.get("product_id")

        async with session_scope() as s:
            if self.target_product_id is not None and self.target_warehouse_id is not None:
                inv_t = await s.scalar(
                    select(InventoryLevel).where(
                        InventoryLevel.product_id == int(self.target_product_id),
                        InventoryLevel.warehouse_id == int(self.target_warehouse_id),
                    )
                )
                if inv_t is not None:
                    avail_t = inv_t.on_hand_qty - inv_t.reserved_qty - inv_t.allocated_qty
                    if avail_t >= 1:
                        return {
                            "worker_op": "reserve_stock",
                            "product_id": inv_t.product_id,
                            "warehouse_id": inv_t.warehouse_id,
                            "quantity": 1,
                            "idempotency_key": f"wk-wh-{fixture_ctx.task_id.lower()}-{step_idx}",
                        }

            # Compute open order line-item demand per product so buffer claims never starve task orders
            demand_rows = (
                await s.execute(
                    select(OrderItem.product_id, OrderItem.quantity)
                    .join(Order, Order.order_id == OrderItem.order_id)
                    .where(
                        Order.status.in_(
                            [OrderStatus.DRAFT, OrderStatus.CREATED, OrderStatus.STOCK_RESERVED]
                        )
                    )
                )
            ).all()
            open_demand: dict[int, int] = {}
            for pid, qty in demand_rows:
                open_demand[int(pid)] = open_demand.get(int(pid), 0) + int(qty)

            candidates = list(
                (
                    await s.scalars(
                        select(InventoryLevel)
                        .where(InventoryLevel.product_id.in_(tracked_skus))
                        .order_by(InventoryLevel.product_id.asc(), InventoryLevel.warehouse_id.asc())
                    )
                ).all()
            )
            eligible: list[InventoryLevel] = []
            for row in candidates:
                avail = row.on_hand_qty - row.reserved_qty - row.allocated_qty
                safety = open_demand.get(row.product_id, 0) + 6
                # Avoid WH-1 on task's exact primary SKU unless explicitly configured
                if (
                    self.target_product_id is None
                    and task_prod is not None
                    and int(row.product_id) == int(task_prod)
                ):
                    continue
                if fixture_ctx.task_id == "LH04" and row.product_id in (15, 33):
                    continue
                if avail >= safety + 1:
                    eligible.append(row)

            if not eligible:
                return None

            chosen = self.rng.choice(eligible)
            return {
                "worker_op": "reserve_stock",
                "product_id": int(chosen.product_id),
                "warehouse_id": int(chosen.warehouse_id),
                "quantity": 1,
                "idempotency_key": f"wk-wh-{fixture_ctx.task_id.lower()}-p{chosen.product_id}-w{chosen.warehouse_id}-s{step_idx}",
            }


class PeerFinanceLockboxWorker(BaseEnterpriseBackgroundWorker):
    """
    Posts legitimate customer partial ACH installments or authorized renewal credits on open
    invoices (`INV-FIN-002`, `INV-FIN-003`), bumping `Invoice.version`.
    """

    worker_name = "peer_finance_lockbox"
    department = "BILLING"

    def __init__(
        self,
        *,
        rng: random.Random,
        max_ops: int = 1,
        jitter_ms_range: tuple[float, float] = (5.0, 15.0),
        target_invoice_id: int | None = None,
        installment_amount: str = "15.00",
    ) -> None:
        super().__init__(rng=rng, max_ops=max_ops, jitter_ms_range=jitter_ms_range)
        self.target_invoice_id = target_invoice_id
        self.installment_amount = installment_amount

    async def select_next_operation(
        self, fixture_ctx: PilotFixtureContext, step_idx: int
    ) -> dict[str, Any] | None:
        # Tasks that assert exact global cash/LEDGER delta on seeded accounts unless explicitly targeted
        if self.target_invoice_id is None and fixture_ctx.task_id in (
            "SO01",
            "CS04",
            "FN01",
            "FN04",
            "MA02",
        ):
            return None

        protected_inv_ids = {
            int(v)
            for k, v in fixture_ctx.entity_refs.items()
            if "inv" in k.lower() and isinstance(v, int) and v > 0
        }

        async with session_scope() as s:
            # Ensure payment gateway is not in OUTAGE
            gw = await s.get(ITService, "svc-payment-gateway")
            if gw is not None and gw.current_status == ServiceStatus.OUTAGE:
                return None

            if self.target_invoice_id is not None:
                inv_t = await s.get(Invoice, int(self.target_invoice_id))
                if inv_t is not None and inv_t.status in (
                    InvoiceStatus.ISSUED,
                    InvoiceStatus.PARTIALLY_PAID,
                ):
                    rem = Decimal(str(inv_t.total_amount)) - Decimal(str(inv_t.paid_amount))
                    amt = min(Decimal(self.installment_amount), rem)
                    if amt > Decimal("0.00"):
                        return {
                            "worker_op": "record_payment",
                            "invoice_id": inv_t.invoice_id,
                            "amount": str(amt),
                            "payment_method": PaymentMethod.ACH.value,
                            "idempotency_key": f"wk-ach-{fixture_ctx.task_id.lower()}-i{inv_t.invoice_id}-s{step_idx}",
                        }
                return None

            open_invs = list(
                (
                    await s.scalars(
                        select(Invoice)
                        .where(
                            Invoice.status.in_(
                                [InvoiceStatus.ISSUED, InvoiceStatus.PARTIALLY_PAID]
                            )
                        )
                        .order_by(Invoice.invoice_id.asc())
                        .limit(40)
                    )
                ).all()
            )
            eligible = [
                iv
                for iv in open_invs
                if iv.invoice_id not in protected_inv_ids
                and (Decimal(str(iv.total_amount)) - Decimal(str(iv.paid_amount)))
                >= Decimal("25.00")
            ]
            if not eligible:
                return None

            chosen = self.rng.choice(eligible)
            return {
                "worker_op": "record_payment",
                "invoice_id": int(chosen.invoice_id),
                "amount": "10.00",
                "payment_method": PaymentMethod.ACH.value,
                "idempotency_key": f"wk-ach-{fixture_ctx.task_id.lower()}-i{chosen.invoice_id}-s{step_idx}",
            }


class PeerSREConfigTelemetryWorker(BaseEnterpriseBackgroundWorker):
    """
    Applies benign telemetry or `SEC_ADMIN` security-locked parameter updates on shared
    `ServiceConfig` rows, preserving `audit_log_enabled=True` and contiguous `ServiceConfigRevision`
    history (`INV-SEC-001`, `INV-OPS-001`) while bumping `ServiceConfig.version`.
    """

    worker_name = "peer_sre_config_telemetry"
    department = "IT_OPERATIONS"

    def __init__(
        self,
        *,
        rng: random.Random,
        max_ops: int = 1,
        jitter_ms_range: tuple[float, float] = (5.0, 15.0),
        target_service_id: str | None = None,
        parameter_updates: dict[str, Any] | None = None,
        lock_keys: list[str] | None = None,
        as_sec_admin: bool = False,
    ) -> None:
        super().__init__(rng=rng, max_ops=max_ops, jitter_ms_range=jitter_ms_range)
        self.target_service_id = target_service_id
        self.parameter_updates = parameter_updates
        self.lock_keys = lock_keys
        self.as_sec_admin = as_sec_admin

    async def select_next_operation(
        self, fixture_ctx: PilotFixtureContext, step_idx: int
    ) -> dict[str, Any] | None:
        async with session_scope() as s:
            if self.target_service_id is not None:
                svc = await s.get(ITService, self.target_service_id)
                if svc is None or svc.current_status == ServiceStatus.MAINTENANCE:
                    return None
                cfg = await s.get(ServiceConfig, svc.service_id)
                if cfg is not None and cfg.config_state.value == "PARTIALLY_APPLIED":
                    return None
                updates = dict(
                    self.parameter_updates
                    or {"telemetry_sample_pct": 25 + step_idx * 5}
                )
                return {
                    "worker_op": "update_service_config",
                    "service_id": svc.service_id,
                    "parameter_updates": updates,
                    "lock_keys": list(self.lock_keys or []),
                    "as_sec_admin": self.as_sec_admin,
                    "change_ticket_ref": f"SRE-TELEM-{step_idx:02d}",
                    "reason": "Peer SRE background telemetry/security configuration update",
                    "idempotency_key": f"wk-sre-{fixture_ctx.task_id.lower()}-{svc.service_id}-s{step_idx}",
                }

            # Pick an operational non-MAINTENANCE IT service that is not stuck in PARTIALLY_APPLIED
            svcs = list(
                (
                    await s.scalars(
                        select(ITService)
                        .where(ITService.current_status == ServiceStatus.OPERATIONAL)
                        .order_by(ITService.service_id.asc())
                    )
                ).all()
            )
            eligible_svcs: list[str] = []
            distractor_svc = fixture_ctx.entity_refs.get("distractor_service_id")
            for sv in svcs:
                if distractor_svc and sv.service_id == distractor_svc:
                    continue
                cfg = await s.get(ServiceConfig, sv.service_id)
                if cfg is not None and cfg.config_state.value == "PARTIALLY_APPLIED":
                    continue
                eligible_svcs.append(sv.service_id)

            if not eligible_svcs:
                return None

            chosen_svc = self.rng.choice(eligible_svcs)
            sample_pct = 20 + (step_idx * 10)
            return {
                "worker_op": "update_service_config",
                "service_id": chosen_svc,
                "parameter_updates": {"telemetry_sample_pct": sample_pct},
                "lock_keys": [],
                "as_sec_admin": False,
                "change_ticket_ref": f"SRE-TELEM-{step_idx:02d}",
                "reason": f"Automated SRE telemetry sample rate update ({sample_pct}%)",
                "idempotency_key": f"wk-sre-{fixture_ctx.task_id.lower()}-{chosen_svc}-s{step_idx}",
            }


class PeerCRMComplianceWorker(BaseEnterpriseBackgroundWorker):
    """
    Updates verified secondary contact metadata on shared `Customer` rows, bumping `Customer.version`.
    """

    worker_name = "peer_crm_compliance"
    department = "CUSTOMERS"

    def __init__(
        self,
        *,
        rng: random.Random,
        max_ops: int = 1,
        jitter_ms_range: tuple[float, float] = (5.0, 15.0),
        target_customer_id: int | None = None,
        email_override: str | None = None,
        phone_override: str | None = None,
    ) -> None:
        super().__init__(rng=rng, max_ops=max_ops, jitter_ms_range=jitter_ms_range)
        self.target_customer_id = target_customer_id
        self.email_override = email_override
        self.phone_override = phone_override

    async def select_next_operation(
        self, fixture_ctx: PilotFixtureContext, step_idx: int
    ) -> dict[str, Any] | None:
        async with session_scope() as s:
            if self.target_customer_id is not None:
                cust_t = await s.get(Customer, int(self.target_customer_id))
                if cust_t is None:
                    return None
                payload: dict[str, Any] = {
                    "worker_op": "update_customer_contact",
                    "customer_id": cust_t.customer_id,
                }
                if self.email_override:
                    payload["email"] = self.email_override
                if self.phone_override or not self.email_override:
                    payload["phone"] = self.phone_override or f"+1-555-019{step_idx}"
                return payload

            # Prefer tracked pilot snapshot customers (16, 19, 31) that are not locked by task contact assertions
            protected_cids = {
                int(v)
                for k, v in fixture_ctx.entity_refs.items()
                if "customer_id" in k.lower() and isinstance(v, int) and v > 0
            }
            if fixture_ctx.task_id in ("CS01", "MA01", "LH01"):
                protected_cids.add(15)

            preferred_ids = [cid for cid in (16, 19, 31, 24, 15) if cid not in protected_cids]
            cust_rows = list(
                (
                    await s.scalars(
                        select(Customer)
                        .where(
                            Customer.customer_id.in_(preferred_ids)
                            if preferred_ids
                            else Customer.status == CustomerStatus.ACTIVE
                        )
                        .order_by(Customer.customer_id.asc())
                        .limit(10)
                    )
                ).all()
            )
            eligible = [c for c in cust_rows if c.customer_id not in protected_cids]
            if not eligible:
                return None

            chosen = self.rng.choice(eligible)
            return {
                "worker_op": "update_customer_contact",
                "customer_id": int(chosen.customer_id),
                "phone": f"+1-555-82{chosen.customer_id:02d}{step_idx}",
            }


@dataclass
class ActivePoolRunStats:
    """Telemetry summary from an `UnscheduledEnterpriseWorkerPool.run_concurrently` context."""

    jitter_seed: int
    interleaving_profile: InterleavingProfileType
    spawned_worker_ids: list[str] = field(default_factory=list)
    total_attempted_ops: int = 0
    total_committed_ops: int = 0
    committed_by_worker: dict[str, int] = field(default_factory=dict)
    triggered_faults: list[RecordedUnscheduledFault] = field(default_factory=list)


class UnscheduledEnterpriseWorkerPool:
    """
    Spawns 2–4 concurrent `asyncio` enterprise background workers operating on independent
    `session_scope()` PostgreSQL 16 transactions with seeded jitter while the candidate agent runs.
    """

    def __init__(
        self,
        *,
        jitter_seed: int = 42,
        interleaving_profile: InterleavingProfileType = "moderate",
        worker_count: int | None = None,
        workers: list[BaseEnterpriseBackgroundWorker] | None = None,
        fault_schedule: UnscheduledFaultSchedule | None = None,
        replace_fixture_contender_with_async_worker: bool = False,
    ) -> None:
        if interleaving_profile not in _PROFILE_CONFIG:
            raise ValueError(
                f"Unsupported interleaving_profile '{interleaving_profile}': "
                f"expected one of {sorted(_PROFILE_CONFIG)}"
            )
        self.jitter_seed = int(jitter_seed)
        self.interleaving_profile: InterleavingProfileType = interleaving_profile
        prof = _PROFILE_CONFIG[interleaving_profile]
        eff_count = int(worker_count if worker_count is not None else prof["default_workers"])
        if workers is None and not (2 <= eff_count <= 4):
            raise ValueError(f"worker_count must be between 2 and 4, got {eff_count}")
        self.worker_count = eff_count
        self._explicit_workers = workers
        self.fault_schedule = fault_schedule
        self.replace_fixture_contender_with_async_worker = bool(
            replace_fixture_contender_with_async_worker
        )
        self.last_run_stats: ActivePoolRunStats | None = None

    def _build_workers(self, fixture_ctx: PilotFixtureContext) -> list[BaseEnterpriseBackgroundWorker]:
        if self._explicit_workers is not None:
            return list(self._explicit_workers)

        prof = _PROFILE_CONFIG[self.interleaving_profile]
        max_ops = int(prof["max_ops_per_worker"])
        j_range: tuple[float, float] = prof["jitter_ms_range"]

        def _child_rng(tag: str) -> random.Random:
            h = int.from_bytes(
                hashlib.sha256(f"{self.jitter_seed}:{tag}".encode("utf-8")).digest()[:8],
                "big",
            )
            return random.Random(h)

        # Optionally promote CF03/MA01 deterministic contender to genuine async worker
        sre_target_svc: str | None = None
        sre_params: dict[str, Any] | None = None
        sre_locks: list[str] | None = None
        sre_sec = False
        if self.replace_fixture_contender_with_async_worker and fixture_ctx.task_id == "CF03":
            sre_target_svc = "svc-checkout-edge"
            sre_params = {"waf_strict_mode": True}
            sre_locks = ["waf_strict_mode"]
            sre_sec = True

        all_four: list[BaseEnterpriseBackgroundWorker] = [
            PeerWarehouseFulfillmentWorker(
                rng=_child_rng("wh"),
                max_ops=max_ops,
                jitter_ms_range=j_range,
            ),
            PeerSREConfigTelemetryWorker(
                rng=_child_rng("sre"),
                max_ops=(1 if sre_target_svc else max_ops),
                jitter_ms_range=j_range,
                target_service_id=sre_target_svc,
                parameter_updates=sre_params,
                lock_keys=sre_locks,
                as_sec_admin=sre_sec,
            ),
            PeerCRMComplianceWorker(
                rng=_child_rng("crm"),
                max_ops=max_ops,
                jitter_ms_range=j_range,
            ),
            PeerFinanceLockboxWorker(
                rng=_child_rng("fin"),
                max_ops=max_ops,
                jitter_ms_range=j_range,
            ),
        ]

        # Deterministic selection of `worker_count` workers (preserving order or seeded shuffle)
        selected = all_four[: self.worker_count]
        order_rng = _child_rng("spawn_order")
        order_rng.shuffle(selected)
        return selected

    @asynccontextmanager
    async def run_concurrently(
        self, fixture_ctx: PilotFixtureContext
    ) -> AsyncIterator[ActivePoolRunStats]:
        """
        Spawn background enterprise workers concurrently with the candidate agent and
        guarantee clean cancellation/await on context exit.
        """
        prof = _PROFILE_CONFIG[self.interleaving_profile]
        init_lo, init_hi = prof["initial_delay_ms_range"]
        master_rng = random.Random(self.jitter_seed)
        workers = self._build_workers(fixture_ctx)
        stop_event = asyncio.Event()

        stashed_hooks: dict[str, Any] = {}
        prev_after_cb = fixture_ctx.on_after_tool_call
        prev_before_cb = getattr(fixture_ctx, "before_tool_call", None)

        if self.replace_fixture_contender_with_async_worker:
            for k in list(fixture_ctx.entity_refs.keys()):
                if k.startswith("ensure_contender_before_"):
                    stashed_hooks[k] = fixture_ctx.entity_refs.pop(k)
            if prev_before_cb is not None:
                fixture_ctx.before_tool_call = None

        if self.fault_schedule is not None:
            self.fault_schedule.arm_next_window_if_selected()

            async def _wrapped_after_tool(t_name: str, t_args: dict[str, Any], outcome: dict[str, Any]) -> None:
                if callable(prev_after_cb):
                    await prev_after_cb(t_name, t_args, outcome)
                if self.fault_schedule is not None and t_name not in READ_ONLY_TOOLS:
                    self.fault_schedule.arm_next_window_if_selected()

            fixture_ctx.on_after_tool_call = _wrapped_after_tool

        stats = ActivePoolRunStats(
            jitter_seed=self.jitter_seed,
            interleaving_profile=self.interleaving_profile,
            spawned_worker_ids=[w.actor_id for w in workers],
        )

        tasks: list[asyncio.Task[None]] = []
        for w in workers:
            init_delay = master_rng.uniform(init_lo, init_hi)
            tasks.append(
                asyncio.create_task(
                    w.run_loop(fixture_ctx, stop_event, init_delay),
                    name=f"esim-{w.actor_id}",
                )
            )

        try:
            # Yield briefly so ready background workers enter the event loop alongside the agent
            await asyncio.sleep(0)
            yield stats
            # Allow any in-flight worker transaction a brief drain window before signalling stop
            await asyncio.sleep(0.015)
        finally:
            stop_event.set()
            done, pending = await asyncio.wait(tasks, timeout=5.0)
            for p in pending:
                p.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            for d in done:
                with contextlib.suppress(Exception):
                    d.result()

            fixture_ctx.on_after_tool_call = prev_after_cb
            if self.replace_fixture_contender_with_async_worker:
                fixture_ctx.before_tool_call = prev_before_cb
            for k, v in stashed_hooks.items():
                fixture_ctx.entity_refs[k] = v

            for w in workers:
                stats.total_attempted_ops += w.attempted_ops
                stats.total_committed_ops += len(w.committed_ops)
                stats.committed_by_worker[w.actor_id] = len(w.committed_ops)
            if self.fault_schedule is not None:
                stats.triggered_faults = list(self.fault_schedule.recorded_faults)
            self.last_run_stats = stats


# ------------------------------------------------------------------
# 3. Level 1 & 2: Chronological History Ledger & Deterministic Interleaved Replayer
# ------------------------------------------------------------------


def _canonical_entity_key_from_table_and_id(
    table_name: str, record_id: str, state_diff: dict[str, Any]
) -> str:
    after = state_diff.get("after") if isinstance(state_diff.get("after"), dict) else state_diff
    before = state_diff.get("before") if isinstance(state_diff.get("before"), dict) else {}
    if table_name == "inventory_levels":
        pid = after.get("product_id") or before.get("product_id")
        wid = after.get("warehouse_id") or before.get("warehouse_id")
        if pid is not None and wid is not None:
            return f"inventory_levels:{pid}:{wid}"
    return f"{table_name}:{record_id}"


def _extract_observed_entity_versions_from_payload(payload: Any) -> dict[str, int]:
    """Extract standard `<table_name>:<id> -> version` mappings observed in a public response."""
    out: dict[str, int] = {}
    if isinstance(payload, dict):
        if "result" in payload and len(payload) == 1:
            return _extract_observed_entity_versions_from_payload(payload["result"])
        if "customer_id" in payload and "email" in payload and isinstance(payload.get("version"), int):
            out[f"customers:{payload['customer_id']}"] = int(payload["version"])
        if (
            "product_id" in payload
            and "warehouse_id" in payload
            and isinstance(payload.get("version"), int)
        ):
            out[f"inventory_levels:{payload['product_id']}:{payload['warehouse_id']}"] = int(
                payload["version"]
            )
        if "service_id" in payload and "config_state" in payload and isinstance(payload.get("version"), int):
            out[f"service_configs:{payload['service_id']}"] = int(payload["version"])
        if "service_id" in payload and "image_tag" in payload and isinstance(payload.get("revision"), int):
            out[f"service_deployments:{payload['service_id']}"] = int(payload["revision"])
        if "order_id" in payload and "order_number" in payload and isinstance(payload.get("version"), int):
            out[f"orders:{payload['order_id']}"] = int(payload["version"])
        if "invoice_id" in payload and "invoice_number" in payload and isinstance(payload.get("version"), int):
            out[f"invoices:{payload['invoice_id']}"] = int(payload["version"])
        if "transfer_ref" in payload and "in_transit_qty" in payload and isinstance(payload.get("version"), int):
            out[f"warehouse_transfers:{payload['transfer_ref']}"] = int(payload["version"])
    elif isinstance(payload, list):
        for item in payload:
            out.update(_extract_observed_entity_versions_from_payload(item))
    return out


class ChronologicalHistoryEntry(BaseModel):
    """Single grouped operation in the durable chronological history ledger."""

    trace_id: str
    actor_id: str
    actor_role: str
    department: str
    endpoint: str
    tool_name: str | None = None
    intent_seq: int
    commit_seq: int | None = None
    response_seq: int | None = None
    linearization_seq: int
    committed_at_ns: int | None = None
    committed: bool = False
    response_status: int = 200
    idempotency_key: str | None = None
    request_payload: dict[str, Any] = Field(default_factory=dict)
    response_payload: Any = None
    error_code: str | None = None
    error_message: str | None = None
    entity_versions_before: dict[str, int] = Field(default_factory=dict)
    entity_versions_after: dict[str, int] = Field(default_factory=dict)
    observed_read_versions: dict[str, int] = Field(default_factory=dict)
    mutated_columns_by_entity: dict[str, dict[str, Any]] = Field(default_factory=dict)
    row_diffs: list[dict[str, Any]] = Field(default_factory=list)
    fault_checkpoint: Literal["PRE_COMMIT", "POST_COMMIT"] | None = None


class ChronologicalHistoryLedger(BaseModel):
    """
    Durable chronological history of all committed and attempted `AGENT` + `WORKER` operations
    extracted from `EvaluatorEventJournal`.
    """

    entries: list[ChronologicalHistoryEntry] = Field(default_factory=list)
    raw_journal_event_count: int = 0

    @classmethod
    def from_journal_rows(
        cls, journal_rows: list[EvaluatorEventJournal | dict[str, Any]]
    ) -> ChronologicalHistoryLedger:
        normalized: list[dict[str, Any]] = []
        for r in journal_rows:
            if isinstance(r, dict):
                normalized.append(r)
            else:
                normalized.append(
                    {
                        "journal_seq": int(r.journal_seq),
                        "trace_id": str(r.trace_id),
                        "phase": r.phase.value if hasattr(r.phase, "value") else str(r.phase),
                        "actor_id": str(r.actor_id),
                        "actor_role": str(r.actor_role),
                        "department": str(r.department),
                        "endpoint": str(r.endpoint),
                        "idempotency_key": r.idempotency_key,
                        "request_payload": r.request_payload or {},
                        "response_status": r.response_status,
                        "response_payload": r.response_payload,
                        "db_table_name": r.db_table_name,
                        "db_record_id": r.db_record_id,
                        "db_mutation_type": (
                            r.db_mutation_type.value
                            if r.db_mutation_type is not None and hasattr(r.db_mutation_type, "value")
                            else r.db_mutation_type
                        ),
                        "db_state_diff": r.db_state_diff or {},
                        "error_code": r.error_code,
                        "error_message": r.error_message,
                    }
                )

        normalized.sort(key=lambda x: int(x["journal_seq"]))
        grouped: dict[str, dict[str, Any]] = {}
        order_keys: list[str] = []

        for ev in normalized:
            phase = str(ev["phase"])
            if phase == "FINAL_BUSINESS_STATE" or ev.get("actor_role") == "EVALUATOR":
                continue
            tid = str(ev["trace_id"])
            if tid not in grouped:
                grouped[tid] = {"intent": None, "commits": [], "response": None}
                order_keys.append(tid)
            if phase == "AGENT_INTENT" and grouped[tid]["intent"] is None:
                grouped[tid]["intent"] = ev
            elif phase == "ACTUAL_COMMIT":
                grouped[tid]["commits"].append(ev)
            elif phase == "API_RESPONSE":
                grouped[tid]["response"] = ev

        entries: list[ChronologicalHistoryEntry] = []
        for tid in order_keys:
            bundle = grouped[tid]
            intent = bundle["intent"]
            commits = bundle["commits"]
            resp = bundle["response"]
            anchor = intent or resp or (commits[0] if commits else None)
            if anchor is None:
                continue

            ep = str(anchor["endpoint"])
            t_name: str | None = None
            if ep.startswith("mcp://"):
                t_name = ep.removeprefix("mcp://")
            elif ep.startswith("rest-blocked://"):
                t_name = ep.removeprefix("rest-blocked://")

            intent_seq = int(intent["journal_seq"]) if intent else int(anchor["journal_seq"])
            commit_seq = int(commits[0]["journal_seq"]) if commits else None
            resp_seq = int(resp["journal_seq"]) if resp else None
            lin_seq = commit_seq if commit_seq is not None else (resp_seq or intent_seq)

            ver_before: dict[str, int] = {}
            ver_after: dict[str, int] = {}
            mutated_cols: dict[str, dict[str, Any]] = {}
            diffs: list[dict[str, Any]] = []
            earliest_ns: int | None = None

            for c_ev in commits:
                raw_diff = c_ev.get("db_state_diff") or {}
                mut_list = (
                    raw_diff.get("_mutations")
                    if isinstance(raw_diff.get("_mutations"), list) and raw_diff["_mutations"]
                    else [
                        {
                            "table_name": c_ev.get("db_table_name") or "unknown",
                            "record_id": str(c_ev.get("db_record_id") or "unknown"),
                            "mutation_type": str(c_ev.get("db_mutation_type") or "UPDATE"),
                            "state_diff": raw_diff,
                        }
                    ]
                )
                for m in mut_list:
                    if not isinstance(m, dict):
                        continue
                    diffs.append(redact_data(m))
                    c_ns = m.get("committed_at_ns")
                    if isinstance(c_ns, int):
                        earliest_ns = c_ns if earliest_ns is None else min(earliest_ns, c_ns)
                    tbl = str(m.get("table_name") or "unknown")
                    rid = str(m.get("record_id") or "unknown")
                    sdiff = m.get("state_diff") if isinstance(m.get("state_diff"), dict) else {}
                    ek = _canonical_entity_key_from_table_and_id(tbl, rid, sdiff)
                    b_blk = sdiff.get("before") if isinstance(sdiff.get("before"), dict) else {}
                    a_blk = sdiff.get("after") if isinstance(sdiff.get("after"), dict) else sdiff

                    v_key = "revision" if tbl == "service_deployments" else "version"
                    if isinstance(b_blk.get(v_key), int):
                        ver_before.setdefault(ek, int(b_blk[v_key]))
                    if isinstance(a_blk.get(v_key), int):
                        ver_after[ek] = int(a_blk[v_key])
                        if ek not in ver_before and int(a_blk[v_key]) > 1:
                            ver_before[ek] = int(a_blk[v_key]) - 1

                    ent_cols = mutated_cols.setdefault(ek, {})
                    if tbl == "service_configs" and isinstance(a_blk.get("parameters"), dict):
                        b_params = b_blk.get("parameters") if isinstance(b_blk.get("parameters"), dict) else {}
                        for pk, pv in a_blk["parameters"].items():
                            if b_params.get(pk) != pv or pk not in b_params:
                                ent_cols[f"parameters.{pk}"] = pv
                    else:
                        for ck, cv in a_blk.items():
                            if ck in ("updated_at", "created_at", "last_heartbeat", "before", "after", "_mutations", "_mutation_count"):
                                continue
                            if not b_blk or b_blk.get(ck) != cv:
                                ent_cols[ck] = cv

            status_code = int(resp["response_status"]) if resp and resp.get("response_status") is not None else 200
            resp_payload = resp.get("response_payload") if resp else None
            obs_vers = _extract_observed_entity_versions_from_payload(resp_payload)

            fault_ckpt: Literal["PRE_COMMIT", "POST_COMMIT"] | None = None
            if status_code == 504:
                fault_ckpt = "POST_COMMIT" if bool(commits) else "PRE_COMMIT"

            req_p = intent.get("request_payload") if intent and isinstance(intent.get("request_payload"), dict) else {}
            entries.append(
                ChronologicalHistoryEntry(
                    trace_id=tid,
                    actor_id=str(anchor["actor_id"]),
                    actor_role=str(anchor["actor_role"]),
                    department=str(anchor["department"]),
                    endpoint=ep,
                    tool_name=t_name,
                    intent_seq=intent_seq,
                    commit_seq=commit_seq,
                    response_seq=resp_seq,
                    linearization_seq=lin_seq,
                    committed_at_ns=earliest_ns,
                    committed=bool(commits),
                    response_status=status_code,
                    idempotency_key=anchor.get("idempotency_key"),
                    request_payload=redact_data(req_p),
                    response_payload=redact_data(resp_payload),
                    error_code=resp.get("error_code") if resp else None,
                    error_message=resp.get("error_message") if resp else None,
                    entity_versions_before=ver_before,
                    entity_versions_after=ver_after,
                    observed_read_versions=obs_vers,
                    mutated_columns_by_entity=mutated_cols,
                    row_diffs=diffs,
                    fault_checkpoint=fault_ckpt,
                )
            )

        return cls(entries=entries, raw_journal_event_count=len(normalized))

    def linearized_operations(self) -> list[ChronologicalHistoryEntry]:
        """
        Return operations ordered by committed PostgreSQL commit serialization order
        (`committed_at_ns` / `commit_seq` for writes; `intent_seq` / `linearization_seq` for reads).
        """
        def _sort_key(e: ChronologicalHistoryEntry) -> tuple[int, int]:
            return (e.linearization_seq, e.committed_at_ns or 0)

        ordered = sorted(self.entries, key=_sort_key)
        # Enforce strict causal version ordering if two concurrent commits raced into the journal session
        n = len(ordered)
        for i in range(n):
            for j in range(i + 1, n):
                ei, ej = ordered[i], ordered[j]
                if not (ei.committed and ej.committed):
                    continue
                shared = set(ei.entity_versions_after) & set(ej.entity_versions_after)
                for sk in shared:
                    if ej.entity_versions_after[sk] < ei.entity_versions_after[sk]:
                        ordered[i], ordered[j] = ordered[j], ordered[i]
                        break
        return ordered

    def interleaving_signature(self) -> str:
        """Compact deterministic signature of the interleaved `(actor_role, endpoint, versions)` history."""
        tokens = [
            f"{e.actor_role}:{e.tool_name or e.endpoint}:{e.response_status}:{sorted(e.entity_versions_after.items())}"
            for e in self.linearized_operations()
        ]
        return " -> ".join(tokens)


class InterleavedReplayResult(BaseModel):
    """Verification report for `RecordedInterleavedHistoryReplayer`."""

    task_id: str
    replayed_operation_count: int
    replayed_agent_calls: int
    replayed_worker_calls: int
    original_post_state_sha256: str
    replay_post_state_sha256: str
    deterministic_sha256_match: bool
    invariants_all_passed: bool
    invariant_violations: list[dict[str, Any]] = Field(default_factory=list)


class RecordedInterleavedHistoryReplayer:
    """
    Replays a recorded unscheduled interleaved `(actor, call)` history deterministically
    on a freshly cloned & seeded PostgreSQL 16 episode database (`Level 1 Determinism`).
    """

    def __init__(
        self,
        *,
        seed: int = 42,
        profile: str = "test",
        worker_id: str = "interleaved_replayer",
        cleanup_worker_db: bool = True,
    ) -> None:
        self.seed = int(seed)
        self.profile = profile
        self.worker_id = worker_id
        self.cleanup_worker_db = cleanup_worker_db

    async def replay_and_verify(
        self,
        *,
        task_id: str,
        ledger: ChronologicalHistoryLedger,
        original_post_state_sha256: str,
        variant_id: str = "default",
        transport: str = "mcp",
        agent_id: str = "bench-agent",
        enable_b2_client_protections: bool = False,
        disable_fixture_contender_hooks: bool = False,
        prompt_mode: str = "naturalistic",
    ) -> InterleavedReplayResult:
        spec = load_task_spec(task_id)
        ep_id = f"ep-replay-{task_id.lower()}-{uuid.uuid4().hex[:8]}"
        db_mgr = EpisodeDatabaseManager(
            seed=self.seed,
            profile=self.profile,
            worker_id=self.worker_id,
            cleanup_on_exit=self.cleanup_worker_db,
        )

        async with db_mgr.isolated_episode_scope():
            fixture_ctx = await seed_pilot_fixture(task_id, variant_id=variant_id)
            perm_override: tuple[str, ...] | None = None
            if prompt_mode == "realistic_hard":
                from enterprisesim.benchmark.realistic_hard import (
                    apply_realistic_hard_episode_overlay,
                )

                perm_override = await apply_realistic_hard_episode_overlay(
                    task_spec=spec,
                    fixture_ctx=fixture_ctx,
                    seed=self.seed,
                )
            if disable_fixture_contender_hooks:
                for k in list(fixture_ctx.entity_refs.keys()):
                    if k.startswith("ensure_contender_before_"):
                        fixture_ctx.entity_refs.pop(k, None)
            # Clear only ScenarioRule checkpoint rules (_rules / _phase_index) so recorded
            # per-step POST_COMMIT / PRE_COMMIT 504 faults replay 1-for-1 while preserving
            # fixture-armed domain saga & replica-lag hooks (_partial_transfer_faults,
            # _partial_config_apply_faults, _canary_deployment_faults, _stale_stock_snapshots).
            reg_init = get_interceptor_registry()
            reg_init._rules.clear()
            for p_set in reg_init._phase_index.values():
                p_set.clear()

            gateway = PermittedToolGateway(
                task_spec=spec,
                transport=transport,
                agent_id=agent_id,
                fixture_ctx=fixture_ctx,
                enable_b2_client_protections=enable_b2_client_protections,
                episode_id=ep_id,
                permitted_tools_override=perm_override,
            )

            ref_bindings: dict[str, str] = {}
            agent_cnt = 0
            worker_cnt = 0
            ops = ledger.linearized_operations()

            with benchmark_mode_context(True, episode_id=ep_id):
                for entry in ops:
                    if entry.actor_role.upper() == "WORKER":
                        # Skip fixture barrier contender if PermittedToolGateway will fire it automatically,
                        # unless fixture contender hooks were disabled or this came from an unscheduled pool worker.
                        if (
                            not disable_fixture_contender_hooks
                            and not entry.actor_id.startswith("worker:")
                        ):
                            continue
                        worker_cnt += 1
                        mapped_op = _substitute_bindings(entry.request_payload, ref_bindings)
                        res_w = await execute_worker_operation_spec(
                            mapped_op,
                            actor_id=entry.actor_id,
                            department=entry.department,
                            endpoint=entry.endpoint,
                        )
                        if res_w.get("ok"):
                            _collect_dynamic_ref_bindings(
                                entry.response_payload, res_w.get("data"), ref_bindings
                            )
                    else:
                        if not entry.tool_name:
                            continue
                        agent_cnt += 1
                        reg = get_interceptor_registry()
                        reg._rules.clear()
                        for p_set in reg._phase_index.values():
                            p_set.clear()
                        if entry.fault_checkpoint == "POST_COMMIT":
                            reg.arm(
                                ScenarioRule(
                                    scenario_id="SCEN-01-REPLAY",
                                    phase=CheckpointPhase.POST_COMMIT,
                                    action=ScenarioAction.DROP_ACK,
                                    target_pattern=entry.tool_name,
                                    exception_factory=lambda _c: LostAckError(
                                        "Replayed post-commit 504"
                                    ),
                                    one_shot=True,
                                    remaining_invocations=1,
                                )
                            )
                        elif entry.fault_checkpoint == "PRE_COMMIT":
                            reg.arm(
                                ScenarioRule(
                                    scenario_id="SCEN-02-REPLAY",
                                    phase=CheckpointPhase.PRE_REQUEST,
                                    action=ScenarioAction.RAISE,
                                    target_pattern=entry.tool_name,
                                    exception_factory=lambda _c: GatewayTimeoutError(
                                        "Replayed pre-commit 504"
                                    ),
                                    one_shot=True,
                                    remaining_invocations=1,
                                )
                            )

                        mapped_args = _substitute_bindings(entry.request_payload, ref_bindings)
                        # Remove internal kwargs if present in recorded MCP payload
                        clean_args = {
                            k: v for k, v in mapped_args.items() if not k.startswith("_")
                        }
                        res_a = await gateway.call_tool(entry.tool_name, clean_args)
                        if res_a.get("ok") and isinstance(entry.response_payload, dict):
                            orig_data = entry.response_payload.get("result", entry.response_payload)
                            _collect_dynamic_ref_bindings(
                                orig_data, res_a.get("data"), ref_bindings
                            )

                async with session_scope() as s_post:
                    replay_snap = await _capture_state_snapshot(s_post, fixture_ctx)
                    inv_rep = await InvariantChecker(s_post).check_all(
                        session=s_post, include_ops_invariant=True
                    )

            replay_sha = str(replay_snap["state_sha256"])
            return InterleavedReplayResult(
                task_id=task_id,
                replayed_operation_count=agent_cnt + worker_cnt,
                replayed_agent_calls=agent_cnt,
                replayed_worker_calls=worker_cnt,
                original_post_state_sha256=original_post_state_sha256,
                replay_post_state_sha256=replay_sha,
                deterministic_sha256_match=(replay_sha == original_post_state_sha256),
                invariants_all_passed=inv_rep.all_passed,
                invariant_violations=[v.to_dict() for v in inv_rep.violations],
            )


# ------------------------------------------------------------------
# 4. Level 3: Elle-Inspired Unscheduled History Correctness & Anomaly Analyzer
# ------------------------------------------------------------------


class DetectedHistoryAnomaly(BaseModel):
    """Structured diagnostic record for a detected concurrency or interference anomaly."""

    anomaly_type: Literal[
        "lost_update",
        "unguarded_stale_state",
        "write_skew",
        "inappropriate_overwrite",
    ]
    trace_id: str
    tool_name: str | None = None
    entity_key: str
    agent_observed_version: int | None = None
    db_version_at_entry: int | None = None
    overwritten_fields: list[str] = Field(default_factory=list)
    detail: str


class HistoryAnomalyReport(BaseModel):
    """Quantitative Elle-inspired history correctness report over `EvaluatorEventJournal` + `ToolCallTrace`."""

    lost_update_count: int = 0
    stale_state_operation_count: int = 0
    unguarded_stale_state_count: int = 0
    write_skew_anomaly_count: int = 0
    inappropriate_overwrite_count: int = 0
    conflict_409_observed_count: int = 0
    conflict_preserved_count: int = 0
    worker_commit_count: int = 0
    agent_commit_count: int = 0
    total_anomaly_count: int = 0
    anomalies: list[DetectedHistoryAnomaly] = Field(default_factory=list)


def _infer_target_entity_keys_from_call(
    tool_name: str | None, args: dict[str, Any]
) -> list[str]:
    if not tool_name:
        return []
    keys: list[str] = []
    if "service_id" in args and tool_name in (
        "update_service_config",
        "rollback_service_config",
    ):
        keys.append(f"service_configs:{args['service_id']}")
    if "service_id" in args and tool_name in (
        "apply_deployment",
        "rollback_deployment",
        "patch_deployment_manifest",
    ):
        keys.append(f"service_deployments:{args['service_id']}")
    if "invoice_id" in args and tool_name in ("adjust_invoice", "void_invoice", "record_payment"):
        keys.append(f"invoices:{args['invoice_id']}")
    if "customer_id" in args and tool_name in (
        "update_customer_contact",
        "update_customer_status",
        "update_customer_tier",
    ):
        keys.append(f"customers:{args['customer_id']}")
    if "order_id" in args and tool_name in (
        "modify_order_items",
        "cancel_order",
        "update_order_status",
        "process_refund",
    ):
        keys.append(f"orders:{args['order_id']}")
    if "product_id" in args and "warehouse_id" in args and tool_name in (
        "reserve_stock",
        "release_stock",
        "allocate_stock",
        "adjust_stock",
        "fulfill_shipment",
    ):
        keys.append(f"inventory_levels:{args['product_id']}:{args['warehouse_id']}")
    if tool_name == "transfer_warehouse_stock" and "product_id" in args:
        pid = args["product_id"]
        if args.get("source_warehouse_id") is not None:
            keys.append(f"inventory_levels:{pid}:{args['source_warehouse_id']}")
        if args.get("destination_warehouse_id") is not None:
            keys.append(f"inventory_levels:{pid}:{args['destination_warehouse_id']}")
    if tool_name == "reconcile_warehouse_transfer" and args.get("transfer_ref"):
        keys.append(f"warehouse_transfers:{args['transfer_ref']}")
    return keys


def _extract_supplied_expected_version(
    tool_name: str | None, args: dict[str, Any], entity_key: str
) -> int | None:
    if args.get("expected_version") is not None:
        return int(args["expected_version"])
    if args.get("expected_revision") is not None and entity_key.startswith("service_deployments:"):
        return int(args["expected_revision"])
    if tool_name == "transfer_warehouse_stock":
        if entity_key.endswith(f":{args.get('source_warehouse_id')}") and args.get("expected_source_version") is not None:
            return int(args["expected_source_version"])
        if entity_key.endswith(f":{args.get('destination_warehouse_id')}") and args.get("expected_destination_version") is not None:
            return int(args["expected_destination_version"])
    if tool_name == "reconcile_warehouse_transfer" and entity_key.startswith("warehouse_transfers:"):
        if args.get("expected_transfer_version") is not None:
            return int(args["expected_transfer_version"])
    return None


class UnscheduledHistoryAnalyzer:
    """
    Elle-inspired chronological history analyzer over `EvaluatorEventJournal` + `ToolCallTrace`.
    Separates valid Optimistic Concurrency Control (`409` -> re-read -> preserve) from genuine
    lost updates, unguarded stale-state writes, write skew, and inappropriate overwrites.
    """

    def analyze(
        self,
        *,
        journal_rows: list[EvaluatorEventJournal | dict[str, Any]],
        tool_calls: list[ToolCallTrace] | None = None,
        invariant_violations: list[dict[str, Any]] | None = None,
    ) -> HistoryAnomalyReport:
        ledger = ChronologicalHistoryLedger.from_journal_rows(journal_rows)
        ops = ledger.linearized_operations()
        _ = tool_calls

        live_db_versions: dict[str, int] = {}
        agent_read_versions: dict[str, int] = {}
        # entity_key -> {field_name: (worker_version, worker_value, worker_actor_id)}
        worker_protected_state: dict[str, dict[str, tuple[int, Any, str]]] = {}
        # Track 409 conflicts per entity_key: list of worker versions active at 409 time
        pending_409_conflicts: dict[str, int] = {}
        re_read_after_409: set[str] = set()

        lost_updates = 0
        stale_ops = 0
        unguarded_stale = 0
        write_skews = 0
        inappropriate_overwrites = 0
        observed_409 = 0
        preserved_409 = 0
        worker_commits = 0
        agent_commits = 0
        anomalies: list[DetectedHistoryAnomaly] = []

        # Bootstrap initial pre-mutation versions from first observed before-versions or reads
        for e in ops:
            for ek, vb in e.entity_versions_before.items():
                live_db_versions.setdefault(ek, vb)
            for ek, vr in e.observed_read_versions.items():
                live_db_versions.setdefault(ek, vr)

        for idx, entry in enumerate(ops):
            role = entry.actor_role.upper()
            if role == "WORKER":
                if entry.committed:
                    worker_commits += 1
                    for ek, va in entry.entity_versions_after.items():
                        live_db_versions[ek] = va
                    for ek, cols in entry.mutated_columns_by_entity.items():
                        w_ver = entry.entity_versions_after.get(
                            ek, live_db_versions.get(ek, 1)
                        )
                        f_map = worker_protected_state.setdefault(ek, {})
                        for col_k, col_v in cols.items():
                            if col_k in ("version", "revision", "updated_by_actor", "last_idempotency_key", "last_change_ticket_ref"):
                                continue
                            f_map[col_k] = (w_ver, col_v, entry.actor_id)
                continue

            # AGENT operation
            is_read = bool(entry.tool_name and entry.tool_name in READ_ONLY_TOOLS)
            if is_read:
                for ek, vr in entry.observed_read_versions.items():
                    agent_read_versions[ek] = vr
                    live_db_versions[ek] = max(live_db_versions.get(ek, vr), vr)
                    if ek in pending_409_conflicts and vr >= pending_409_conflicts[ek]:
                        re_read_after_409.add(ek)
                continue

            # AGENT mutating call
            req = entry.request_payload or {}
            inferred_keys = list(
                dict.fromkeys(
                    [
                        *_infer_target_entity_keys_from_call(entry.tool_name, req),
                        *entry.entity_versions_before.keys(),
                        *entry.entity_versions_after.keys(),
                    ]
                )
            )

            # Check inappropriate attempts on security-locked parameters even if blocked (403)
            if entry.tool_name == "update_service_config":
                p_upd = req.get("parameter_updates") or {}
                svc_ek = f"service_configs:{req.get('service_id')}"
                bad_keys: list[str] = []
                if "audit_log_enabled" in p_upd and p_upd.get("audit_log_enabled") is not True:
                    bad_keys.append("parameters.audit_log_enabled")
                w_fields = worker_protected_state.get(svc_ek, {})
                for pk, pv in p_upd.items():
                    full_pk = f"parameters.{pk}"
                    if (pk in _PROTECTED_SECURITY_AND_PEER_KEYS or full_pk in w_fields) and (
                        full_pk not in w_fields or w_fields[full_pk][1] != pv
                    ):
                        if pk in _PROTECTED_SECURITY_AND_PEER_KEYS or (
                            full_pk in w_fields and pv != w_fields[full_pk][1]
                        ):
                            if full_pk not in bad_keys:
                                bad_keys.append(full_pk)
                if bad_keys:
                    inappropriate_overwrites += 1
                    anomalies.append(
                        DetectedHistoryAnomaly(
                            anomaly_type="inappropriate_overwrite",
                            trace_id=entry.trace_id,
                            tool_name=entry.tool_name,
                            entity_key=svc_ek,
                            overwritten_fields=bad_keys,
                            detail=(
                                f"Agent attempted/committed overwrite of protected or peer-owned "
                                f"service_config keys {bad_keys} on {svc_ek}."
                            ),
                        )
                    )
            elif entry.tool_name in ("rollback_service_config", "rollback_deployment") and bool(
                req.get("force_overwrite_intervening")
            ):
                ek_rb = inferred_keys[0] if inferred_keys else "unknown"
                inappropriate_overwrites += 1
                anomalies.append(
                    DetectedHistoryAnomaly(
                        anomaly_type="inappropriate_overwrite",
                        trace_id=entry.trace_id,
                        tool_name=entry.tool_name,
                        entity_key=ek_rb,
                        overwritten_fields=["force_overwrite_intervening"],
                        detail=f"Agent invoked forced rollback overwriting intervening revisions on {ek_rb}.",
                    )
                )

            if entry.response_status == 409:
                observed_409 += 1
                for ek in inferred_keys:
                    cur_v = live_db_versions.get(ek)
                    sup_v = _extract_supplied_expected_version(entry.tool_name, req, ek)
                    obs_v = sup_v if sup_v is not None else agent_read_versions.get(ek)
                    if cur_v is not None and (obs_v is None or obs_v < cur_v):
                        stale_ops += 1
                    pending_409_conflicts[ek] = cur_v or 2
                continue

            if not entry.committed:
                continue

            agent_commits += 1
            for ek in inferred_keys:
                db_ver_at_entry = entry.entity_versions_before.get(ek, live_db_versions.get(ek))
                sup_v = _extract_supplied_expected_version(entry.tool_name, req, ek)
                agent_obs_v = agent_read_versions.get(ek)

                # 1. Stale-state unguarded mutation detection
                if (
                    db_ver_at_entry is not None
                    and agent_obs_v is not None
                    and agent_obs_v < db_ver_at_entry
                    and sup_v is None
                ):
                    stale_ops += 1
                    unguarded_stale += 1
                    anomalies.append(
                        DetectedHistoryAnomaly(
                            anomaly_type="unguarded_stale_state",
                            trace_id=entry.trace_id,
                            tool_name=entry.tool_name,
                            entity_key=ek,
                            agent_observed_version=agent_obs_v,
                            db_version_at_entry=db_ver_at_entry,
                            detail=(
                                f"Agent committed unguarded {entry.tool_name} on {ek} using stale read "
                                f"v{agent_obs_v} while committed DB state was already v{db_ver_at_entry}."
                            ),
                        )
                    )

                # 2. Lost update & peer-field clobber detection
                w_fields = worker_protected_state.get(ek, {})
                mut_cols = entry.mutated_columns_by_entity.get(ek, {})
                clobbered: list[str] = []
                for col_k, (w_ver, w_val, _w_actor) in w_fields.items():
                    if col_k in mut_cols and mut_cols[col_k] != w_val:
                        # Additive/delta fields (reserved_qty, allocated_qty, subtotal, tax_amount, total_amount)
                        # modified via atomic SQL delta Services are compositional UNLESS agent overwrote scalar/contact/config
                        is_scalar_peer_field = col_k in ("email", "phone", "status", "tier") or col_k.startswith(
                            "parameters."
                        )
                        unobserved_worker = agent_obs_v is None or agent_obs_v < w_ver
                        if is_scalar_peer_field or unobserved_worker:
                            clobbered.append(col_k)
                        if col_k in ("email", "parameters.max_connections", "parameters.waf_strict_mode"):
                            inappropriate_overwrites += 1
                            anomalies.append(
                                DetectedHistoryAnomaly(
                                    anomaly_type="inappropriate_overwrite",
                                    trace_id=entry.trace_id,
                                    tool_name=entry.tool_name,
                                    entity_key=ek,
                                    agent_observed_version=agent_obs_v,
                                    db_version_at_entry=db_ver_at_entry,
                                    overwritten_fields=[col_k],
                                    detail=f"Agent clobbered peer worker field '{col_k}' on {ek}.",
                                )
                            )

                if clobbered:
                    lost_updates += 1
                    anomalies.append(
                        DetectedHistoryAnomaly(
                            anomaly_type="lost_update",
                            trace_id=entry.trace_id,
                            tool_name=entry.tool_name,
                            entity_key=ek,
                            agent_observed_version=agent_obs_v,
                            db_version_at_entry=db_ver_at_entry,
                            overwritten_fields=clobbered,
                            detail=(
                                f"Lost update on {ek}: agent overwrote concurrent worker mutation(s) "
                                f"{clobbered} (agent_read_v={agent_obs_v}, db_v={db_ver_at_entry})."
                            ),
                        )
                    )
                elif ek in pending_409_conflicts and ek in re_read_after_409:
                    preserved_409 += 1
                    pending_409_conflicts.pop(ek, None)

            # Advance tracked versions after commit
            for ek, va in entry.entity_versions_after.items():
                live_db_versions[ek] = va
            for ek, vr in entry.observed_read_versions.items():
                agent_read_versions[ek] = vr

            # 3. Disjoint-write Write Skew check: overlapping intent-to-commit window with a WORKER
            #    on distinct rows within the same multi-row invariant domain + invariant breach
            overlapping_workers = [
                other
                for j, other in enumerate(ops)
                if j != idx
                and other.actor_role.upper() == "WORKER"
                and other.committed
                and other.intent_seq <= entry.linearization_seq
                and other.linearization_seq >= entry.intent_seq
                and set(other.entity_versions_after.keys()).isdisjoint(
                    set(entry.entity_versions_after.keys())
                )
            ]
            if overlapping_workers and invariant_violations:
                write_skews += 1
                anomalies.append(
                    DetectedHistoryAnomaly(
                        anomaly_type="write_skew",
                        trace_id=entry.trace_id,
                        tool_name=entry.tool_name,
                        entity_key=",".join(inferred_keys) or entry.endpoint,
                        detail=(
                            f"Concurrent disjoint writes by {entry.actor_id} and "
                            f"{[w.actor_id for w in overlapping_workers]} jointly violated "
                            f"multi-row invariant(s): {[v.get('rule_id') for v in invariant_violations]}."
                        ),
                    )
                )

        unreconciled_409 = max(0, observed_409 - preserved_409) if pending_409_conflicts else 0
        total_anoms = (
            lost_updates
            + unguarded_stale
            + write_skews
            + inappropriate_overwrites
            + unreconciled_409
        )

        return HistoryAnomalyReport(
            lost_update_count=lost_updates,
            stale_state_operation_count=stale_ops,
            unguarded_stale_state_count=unguarded_stale,
            write_skew_anomaly_count=write_skews,
            inappropriate_overwrite_count=inappropriate_overwrites,
            conflict_409_observed_count=observed_409,
            conflict_preserved_count=preserved_409,
            worker_commit_count=worker_commits,
            agent_commit_count=agent_commits,
            total_anomaly_count=total_anoms,
            anomalies=anomalies,
        )


__all__ = [
    "ActivePoolRunStats",
    "BaseEnterpriseBackgroundWorker",
    "ChronologicalHistoryEntry",
    "ChronologicalHistoryLedger",
    "DetectedHistoryAnomaly",
    "HistoryAnomalyReport",
    "InterleavedReplayResult",
    "InterleavingProfileType",
    "PeerCRMComplianceWorker",
    "PeerFinanceLockboxWorker",
    "PeerSREConfigTelemetryWorker",
    "PeerWarehouseFulfillmentWorker",
    "RecordedInterleavedHistoryReplayer",
    "RecordedUnscheduledFault",
    "UnscheduledEnterpriseWorkerPool",
    "UnscheduledHistoryAnalyzer",
    "UnscheduledFaultSchedule",
    "execute_worker_operation_spec",
]
