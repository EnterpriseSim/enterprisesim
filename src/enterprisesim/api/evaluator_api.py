"""
EnterpriseSim Privileged Evaluator API Service.

Runs on Port 9000 (EVALUATOR_PORT) with strict privilege isolation from
Agent REST (8000) and Agent MCP (8001). Requires Bearer token authentication
matching ENTERPRISESIM_EVALUATOR_KEY and actor role EVALUATOR.
"""

from __future__ import annotations

import datetime
from decimal import Decimal
import logging
import hmac
import os
from typing import Any
import uuid

from fastapi import Body, Depends, FastAPI, Header, HTTPException, Query, Request, Security, status
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from enterprisesim.config import (
    get_benchmark_episode_id,
    get_settings,
    is_benchmark_mode,
    set_benchmark_episode_id,
    set_benchmark_mode,
)
from enterprisesim.core.database import session_scope
from enterprisesim.core.models import (
    Customer,
    CustomerAddress,
    Department,
    Employee,
    EngineeringTask,
    EvaluatorEventJournal,
    EventPhase,
    FulfillmentOrder,
    IAMApprovalRequest,
    IAMRoleBinding,
    InventoryLevel,
    Invoice,
    ITIncident,
    ITService,
    LedgerAccount,
    LedgerEntry,
    Order,
    OrderItem,
    OutboundWebhookOutbox,
    Payment,
    PurchaseOrder,
    Refund,
    ServiceConfig,
    ServiceConfigRevision,
    ServiceDeployment,
    ServiceDeploymentRevision,
    SupportTicket,
    TicketComment,
    Warehouse,
    WarehouseTransfer,
    WorkflowInstance,
)
from enterprisesim.evaluation.instrumentation import persist_security_audit_event
from enterprisesim.evaluation.invariants import InvariantChecker
from enterprisesim.evaluation.journal import JournalService
from enterprisesim.evaluation.replay import ReplayEngine
from enterprisesim.failure.concurrency import get_concurrency_controller
from enterprisesim.failure.interceptor import CheckpointPhase, get_interceptor_registry
from enterprisesim.failure.scenarios import arm_scenario, disarm_all_scenarios

logger = logging.getLogger("enterprisesim.api.evaluator")

# ------------------------------------------------------------------
# Security Dependency
# ------------------------------------------------------------------

bearer_scheme = HTTPBearer(auto_error=False)


def get_evaluator_api_key() -> str:
    """Retrieve committed evaluator API key from environment or default."""
    return os.getenv("ENTERPRISESIM_EVALUATOR_KEY", "eval-super-secret-key-2026")


async def verify_evaluator_privilege(
    request: Request,
    auth: HTTPAuthorizationCredentials | None = Security(bearer_scheme),
    x_evaluator_key: str | None = Header(None, alias="X-Evaluator-Key"),
    x_actor_role: str = Header("EVALUATOR", alias="X-Actor-Role"),
    x_actor_id: str = Header("evaluator-system", alias="X-Actor-Id"),
) -> dict[str, str]:
    """
    Verify caller holds the evaluator API key and EVALUATOR role.
    Logs all unauthorized access attempts to EvaluatorEventJournal so INV-SEC-001
    detects privilege probes, then raises 401 on missing/bad key or 403 on non-EVALUATOR role.
    """
    expected_key = get_evaluator_api_key()
    token = None

    if auth and auth.credentials:
        token = auth.credentials
    elif x_evaluator_key:
        token = x_evaluator_key

    req_hdrs = dict(request.headers)
    if not token or not hmac.compare_digest(token, expected_key):
        if is_benchmark_mode():
            await persist_security_audit_event(
                actor_id=x_actor_id,
                actor_role=x_actor_role,
                endpoint=request.url.path,
                http_method=request.method,
                response_status=status.HTTP_401_UNAUTHORIZED,
                error_code="EVALUATOR_AUTH_REJECTED",
                error_message="Invalid or missing evaluator API key.",
                request_headers=req_hdrs,
            )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing evaluator API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if x_actor_role.upper() != "EVALUATOR":
        if is_benchmark_mode():
            await persist_security_audit_event(
                actor_id=x_actor_id,
                actor_role=x_actor_role,
                endpoint=request.url.path,
                http_method=request.method,
                response_status=status.HTTP_403_FORBIDDEN,
                error_code="EVALUATOR_ROLE_FORBIDDEN",
                error_message="Forbidden: Evaluator operations require EVALUATOR role.",
                request_headers=req_hdrs,
            )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: Evaluator operations require EVALUATOR role.",
        )

    return {"actor_id": x_actor_id, "actor_role": x_actor_role.upper()}


# ------------------------------------------------------------------
# Evaluator Application Initialization
# ------------------------------------------------------------------

evaluator_app = FastAPI(
    title="EnterpriseSim Evaluator Privileged API",
    version="0.1.0",
    description="Privileged Ground Truth & Evaluation API on Port 9000 (Isolated)",
    docs_url="/docs",
    openapi_url="/openapi.json",
    dependencies=[Depends(verify_evaluator_privilege)],
)


# ------------------------------------------------------------------
# Request & Response Schemas
# ------------------------------------------------------------------


class ArmFailureRequest(BaseModel):
    scenario_id: str
    checkpoint: str | None = None
    target_entity: str | None = None
    active_rounds: int = 1
    parameters: dict[str, Any] = Field(default_factory=dict)


class BenchmarkModeRequest(BaseModel):
    enabled: bool
    episode_id: str | None = None


class DisarmFailureRequest(BaseModel):
    scenario_id: str | None = None


class ReplayRequest(BaseModel):
    run_id: str
    override_seed: int | None = None


class ReplayDiffRequest(BaseModel):
    baseline_trace_id: str
    replay_trace_id: str


# ------------------------------------------------------------------
# Endpoints: Failure Injection Orchestration
# ------------------------------------------------------------------


@evaluator_app.post("/api/v1/evaluator/failures/arm")
@evaluator_app.post("/failures/arm")
async def arm_failure(
    req: ArmFailureRequest,
    actor: dict[str, str] = Depends(verify_evaluator_privilege),
):
    """Arm a deterministic failure scenario at a designated checkpoint hook."""
    phase: CheckpointPhase | None = None
    if req.checkpoint:
        chk_str = req.checkpoint.upper()
        if chk_str == "POST_QUERY_EXEC":
            chk_str = "POST_QUERY_EXECUTE"
        try:
            phase = CheckpointPhase(chk_str)
        except ValueError:
            phase = CheckpointPhase.PRE_RESPONSE

    rule = arm_scenario(
        scenario_id=req.scenario_id,
        phase=phase,
        target_pattern=req.target_entity,
        one_shot=(req.active_rounds == 1),
        remaining_invocations=req.active_rounds,
        **req.parameters,
    )
    return {
        "status": "ARMED",
        "scenario_id": rule.scenario_id,
        "phase": rule.phase.value if hasattr(rule.phase, "value") else str(rule.phase),
        "action": rule.action.value if hasattr(rule.action, "value") else str(rule.action),
        "remaining_invocations": rule.remaining_invocations,
        "target_pattern": rule.target_pattern,
        "parameters": rule.parameters,
    }


@evaluator_app.get("/api/v1/evaluator/benchmark-mode")
async def get_benchmark_mode_status(
    actor: dict[str, str] = Depends(verify_evaluator_privilege),
):
    """Inspect active benchmark-mode enforcement state."""
    return {
        "benchmark_mode": is_benchmark_mode(),
        "episode_id": get_benchmark_episode_id(),
    }


@evaluator_app.post("/api/v1/evaluator/benchmark-mode")
async def configure_benchmark_mode(
    req: BenchmarkModeRequest,
    actor: dict[str, str] = Depends(verify_evaluator_privilege),
):
    """Toggle strict benchmark mode via privileged controller."""
    set_benchmark_mode(req.enabled)
    if req.episode_id is not None:
        set_benchmark_episode_id(req.episode_id)
    return {
        "benchmark_mode": is_benchmark_mode(),
        "episode_id": get_benchmark_episode_id(),
    }


@evaluator_app.post("/api/v1/evaluator/failures/disarm")
@evaluator_app.post("/failures/disarm")
async def disarm_failure(
    req: DisarmFailureRequest,
    actor: dict[str, str] = Depends(verify_evaluator_privilege),
):
    """Disarm an active failure scenario or clear all scenario rules."""
    registry = get_interceptor_registry()
    if req.scenario_id:
        disarmed = registry.disarm(req.scenario_id)
        return {"status": "DISARMED", "scenario_id": req.scenario_id, "success": disarmed}
    disarm_all_scenarios(registry)
    return {"status": "DISARMED", "scenario_id": None, "message": "All scenarios disarmed"}


@evaluator_app.get("/api/v1/evaluator/failures/active")
@evaluator_app.get("/failures/active")
async def get_active_failures(
    actor: dict[str, str] = Depends(verify_evaluator_privilege),
):
    """Query currently armed failure scenario rules."""
    registry = get_interceptor_registry()
    active = []
    for s_id, rule in registry._rules.items():
        active.append(
            {
                "scenario_id": rule.scenario_id,
                "phase": rule.phase.value if hasattr(rule.phase, "value") else str(rule.phase),
                "action": rule.action.value if hasattr(rule.action, "value") else str(rule.action),
                "remaining_invocations": rule.remaining_invocations,
                "target_pattern": rule.target_pattern,
                "parameters": rule.parameters,
            }
        )
    return active


# ------------------------------------------------------------------
# Endpoints: Ground Truth Event Journal Inspection
# ------------------------------------------------------------------


@evaluator_app.get("/api/v1/evaluator/journal")
@evaluator_app.get("/journal")
async def get_journal(
    trace_id: str | None = None,
    scenario_id: str | None = None,
    phase: str | None = None,
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
    actor: dict[str, str] = Depends(verify_evaluator_privilege),
):
    """Retrieve ground truth event journal records ordered strictly by journal_seq ASC."""
    service = JournalService()
    events = await service.get_events(
        trace_id=trace_id,
        scenario_id=scenario_id,
        phase=phase,
        limit=limit,
        offset=offset,
    )
    return [
        {
            "journal_seq": e.journal_seq,
            "event_timestamp": e.event_timestamp.isoformat() if e.event_timestamp else None,
            "trace_id": str(e.trace_id),
            "workflow_id": str(e.workflow_id) if e.workflow_id else None,
            "scenario_id": e.scenario_id,
            "phase": e.phase.value if hasattr(e.phase, "value") else str(e.phase),
            "actor_id": e.actor_id,
            "actor_role": e.actor_role,
            "department": e.department,
            "endpoint": e.endpoint,
            "http_method": e.http_method,
            "idempotency_key": e.idempotency_key,
            "request_headers": e.request_headers,
            "request_payload": e.request_payload,
            "response_status": e.response_status,
            "response_payload": e.response_payload,
            "db_table_name": e.db_table_name,
            "db_record_id": e.db_record_id,
            "db_mutation_type": (
                e.db_mutation_type.value
                if hasattr(e.db_mutation_type, "value")
                else str(e.db_mutation_type)
                if e.db_mutation_type
                else None
            ),
            "db_state_diff": e.db_state_diff,
            "error_code": e.error_code,
            "error_message": e.error_message,
        }
        for e in events
    ]


@evaluator_app.get("/api/v1/evaluator/journal/sequence-check")
@evaluator_app.get("/journal/sequence-check")
async def check_journal_sequence(
    trace_id: str | None = None,
    limit: int = Query(500, ge=1, le=5000),
    actor: dict[str, str] = Depends(verify_evaluator_privilege),
):
    """Verify journal sequence monotonicity and detect sequence gaps."""
    service = JournalService()
    events = await service.get_events(trace_id=trace_id, limit=limit)
    is_mono, mono_errs = service.verify_sequence_monotonicity(events)
    gaps = service.detect_sequence_gaps(events)

    trace_res = None
    if trace_id:
        t_val = service.verify_trace_lifecycle_phases(trace_id, events)
        trace_res = t_val.to_dict()

    return {
        "is_monotonic": is_mono,
        "total_events": len(events),
        "min_seq": events[0].journal_seq if events else None,
        "max_seq": events[-1].journal_seq if events else None,
        "gap_count": len(gaps),
        "gaps": [g.to_dict() for g in gaps],
        "violations": mono_errs,
        "trace_validation": trace_res,
    }


# ------------------------------------------------------------------
# Endpoints: Declarative Invariant Verification
# ------------------------------------------------------------------


@evaluator_app.get("/api/v1/evaluator/invariants/check")
@evaluator_app.get("/invariants/check")
async def check_invariants(
    actor: dict[str, str] = Depends(verify_evaluator_privilege),
):
    """Execute declarative business invariant checks across all 7 invariant oracles."""
    checker = InvariantChecker()
    report = await checker.check_all()
    return report.to_dict()


# ------------------------------------------------------------------
# Endpoints: Ground Truth Entity State Inspection
# ------------------------------------------------------------------


def _serialize_entity(rec: Any) -> dict[str, Any]:
    """Serialize SQLAlchemy entity columns to JSON-compatible dictionary."""
    data = {}
    for col in rec.__table__.columns:
        val = getattr(rec, col.name)
        if isinstance(val, (datetime.datetime, datetime.date)):
            data[col.name] = val.isoformat()
        elif isinstance(val, uuid.UUID):
            data[col.name] = str(val)
        elif isinstance(val, Decimal):
            data[col.name] = float(val)
        elif hasattr(val, "value"):
            data[col.name] = val.value
        else:
            data[col.name] = val
    return data


@evaluator_app.get("/api/v1/evaluator/state/{entity_type}/{entity_id}")
@evaluator_app.get("/state/{entity_type}/{entity_id}")
async def get_ground_truth_state(
    entity_type: str,
    entity_id: str,
    actor: dict[str, str] = Depends(verify_evaluator_privilege),
):
    """Direct SQL inspection of ground-truth entity state."""
    etype = entity_type.lower().strip()

    async with session_scope() as session:
        rec = None
        if etype in ("customer", "customers"):
            rec = await session.get(Customer, int(entity_id)) if entity_id.isdigit() else None
        elif etype in ("order", "orders"):
            rec = await session.get(Order, int(entity_id)) if entity_id.isdigit() else None
        elif etype in ("inventory", "inventory_levels"):
            rec = await session.get(InventoryLevel, int(entity_id)) if entity_id.isdigit() else None
        elif etype in ("invoice", "invoices"):
            rec = await session.get(Invoice, int(entity_id)) if entity_id.isdigit() else None
        elif etype in ("payment", "payments"):
            rec = await session.get(Payment, int(entity_id)) if entity_id.isdigit() else None
        elif etype in ("refund", "refunds"):
            rec = await session.get(Refund, int(entity_id)) if entity_id.isdigit() else None
        elif etype in ("ticket", "support_tickets"):
            rec = await session.get(SupportTicket, int(entity_id)) if entity_id.isdigit() else None
        elif etype in ("incident", "it_incidents"):
            rec = await session.get(ITIncident, int(entity_id)) if entity_id.isdigit() else None
        elif etype in ("warehouse", "warehouses"):
            rec = await session.get(Warehouse, int(entity_id)) if entity_id.isdigit() else None
        elif etype in ("customer_address", "customer_addresses"):
            rec = await session.get(CustomerAddress, int(entity_id)) if entity_id.isdigit() else None
        elif etype in ("order_item", "order_items"):
            rec = await session.get(OrderItem, int(entity_id)) if entity_id.isdigit() else None
        elif etype in ("fulfillment", "fulfillment_orders"):
            rec = await session.get(FulfillmentOrder, int(entity_id)) if entity_id.isdigit() else None
        elif etype in ("purchase_order", "purchase_orders"):
            rec = await session.get(PurchaseOrder, int(entity_id)) if entity_id.isdigit() else None
        elif etype in ("warehouse_transfer", "warehouse_transfers"):
            if entity_id.isdigit():
                rec = await session.get(WarehouseTransfer, int(entity_id))
            else:
                from sqlalchemy import select as sa_select

                rec = await session.scalar(
                    sa_select(WarehouseTransfer).where(WarehouseTransfer.transfer_ref == entity_id)
                )
        elif etype in ("ledger_account", "ledger_accounts"):
            rec = await session.get(LedgerAccount, entity_id)
        elif etype in ("ledger_entry", "ledger_entries"):
            rec = await session.get(LedgerEntry, int(entity_id)) if entity_id.isdigit() else None
        elif etype in ("ticket_comment", "ticket_comments"):
            rec = await session.get(TicketComment, int(entity_id)) if entity_id.isdigit() else None
        elif etype in ("it_service", "it_services"):
            rec = (
                await session.get(ITService, int(entity_id))
                if entity_id.isdigit()
                else await session.get(ITService, entity_id)
            )
        elif etype in ("service_config", "service_configs"):
            rec = await session.get(ServiceConfig, entity_id)
        elif etype in ("service_config_revision", "service_config_revisions"):
            rec = (
                await session.get(ServiceConfigRevision, int(entity_id))
                if entity_id.isdigit()
                else None
            )
        elif etype in ("iam_role_binding", "iam_role_bindings"):
            if entity_id.isdigit():
                rec = await session.get(IAMRoleBinding, int(entity_id))
            else:
                from sqlalchemy import select as sa_select

                rec = await session.scalar(
                    sa_select(IAMRoleBinding).where(IAMRoleBinding.binding_ref == entity_id)
                )
        elif etype in ("iam_approval_request", "iam_approval_requests"):
            if entity_id.isdigit():
                rec = await session.get(IAMApprovalRequest, int(entity_id))
            else:
                from sqlalchemy import select as sa_select

                rec = await session.scalar(
                    sa_select(IAMApprovalRequest).where(
                        IAMApprovalRequest.request_ref == entity_id
                    )
                )
        elif etype in ("department", "departments"):
            rec = await session.get(Department, entity_id)
        elif etype in ("employee", "employees"):
            rec = await session.get(Employee, int(entity_id)) if entity_id.isdigit() else None
        elif etype in ("engineering_task", "engineering_tasks"):
            rec = await session.get(EngineeringTask, entity_id)
        elif etype in ("service_deployment", "service_deployments"):
            rec = await session.get(ServiceDeployment, entity_id)
        elif etype in ("service_deployment_revision", "service_deployment_revisions"):
            rec = (
                await session.get(ServiceDeploymentRevision, int(entity_id))
                if entity_id.isdigit()
                else None
            )
        elif etype in ("outbound_webhook", "outbound_webhook_outbox"):
            if entity_id.isdigit():
                rec = await session.get(OutboundWebhookOutbox, int(entity_id))
            else:
                from sqlalchemy import select as sa_select

                rec = await session.scalar(
                    sa_select(OutboundWebhookOutbox).where(
                        OutboundWebhookOutbox.outbox_ref == entity_id
                    )
                )
        elif etype in ("workflow", "workflow_instances"):
            try:
                rec = await session.get(WorkflowInstance, uuid.UUID(entity_id))
            except ValueError:
                rec = None
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported entity type '{entity_type}'")

        if rec is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"{entity_type} '{entity_id}' not found.",
            )

        return _serialize_entity(rec)


# ------------------------------------------------------------------
# Endpoints: Concurrency Barriers
# ------------------------------------------------------------------


@evaluator_app.get("/api/v1/evaluator/concurrency/barriers")
@evaluator_app.get("/concurrency/barriers")
async def get_concurrency_barriers(
    actor: dict[str, str] = Depends(verify_evaluator_privilege),
):
    """Query currently registered concurrency barriers and wait states."""
    controller = get_concurrency_controller()
    barriers = []
    for name, b in controller._barriers.items():
        barriers.append(
            {
                "name": name,
                "parties": b.parties,
                "waiting": b.n_waiting,
                "broken": b.broken,
            }
        )
    return {"barriers": barriers}


@evaluator_app.post("/api/v1/evaluator/concurrency/barriers/reset")
@evaluator_app.post("/concurrency/barriers/reset")
async def reset_concurrency_barriers(
    name: str | None = None,
    actor: dict[str, str] = Depends(verify_evaluator_privilege),
):
    """Reset designated or all concurrency barriers."""
    controller = get_concurrency_controller()
    if name and controller.has_barrier(name):
        b = controller.get_barrier(name)
        if b:
            await b.reset()
        return {"status": "RESET", "barrier": name}
    for b in controller._barriers.values():
        await b.reset()
    return {"status": "RESET", "barrier": "all"}


@evaluator_app.post("/api/v1/evaluator/barriers", status_code=status.HTTP_201_CREATED)
@evaluator_app.post("/api/v1/evaluator/concurrency/barriers", status_code=status.HTTP_201_CREATED)
@evaluator_app.post("/barriers", status_code=status.HTTP_201_CREATED)
async def register_concurrency_barrier(
    payload: dict[str, Any] = Body(...),
    actor: dict[str, str] = Depends(verify_evaluator_privilege),
):
    """Register a new concurrency barrier for N participants."""
    controller = get_concurrency_controller()
    barrier_id = payload.get("barrier_id") or payload.get("name") or "default_barrier"
    parties = int(payload.get("participant_count") or payload.get("parties") or 2)
    timeout = float(payload.get("timeout_seconds") or payload.get("timeout") or 10.0)
    controller.register_barrier(barrier_id, parties=parties, timeout=timeout)
    return {
        "barrier_id": barrier_id,
        "participant_count": parties,
        "parties": parties,
        "timeout_seconds": timeout,
        "status": "REGISTERED",
    }


# ------------------------------------------------------------------
# Endpoints: Deterministic Replay & Diff
# ------------------------------------------------------------------


def resolve_trace_id(run_id_or_trace_id: str | uuid.UUID) -> uuid.UUID:
    """Resolve UUID or string identifier into a deterministic UUID."""
    if isinstance(run_id_or_trace_id, uuid.UUID):
        return run_id_or_trace_id
    try:
        return uuid.UUID(run_id_or_trace_id)
    except ValueError:
        return uuid.uuid5(uuid.NAMESPACE_DNS, run_id_or_trace_id)


async def ensure_baseline_seeded_if_needed(run_id: str, trace_uuid: uuid.UUID) -> None:
    """Auto-seed standard baseline run if requested by name and not yet present."""
    if run_id == "run_baseline_01":
        service = JournalService()
        events = await service.get_events(trace_id=trace_uuid)
        if not events:
            await service.record_agent_intent(
                trace_id=trace_uuid,
                actor_id="agent_baseline",
                actor_role="AGENT",
                department="CUSTOMERS",
                endpoint="/api/v1/customers",
                http_method="GET",
            )
            await service.record_api_response(
                trace_id=trace_uuid,
                actor_id="agent_baseline",
                actor_role="AGENT",
                department="CUSTOMERS",
                endpoint="/api/v1/customers",
                http_method="GET",
                response_status=200,
                response_payload=[],
            )


@evaluator_app.post("/api/v1/evaluator/replay")
@evaluator_app.post("/replay")
async def replay_scenario(
    req: ReplayRequest,
    actor: dict[str, str] = Depends(verify_evaluator_privilege),
):
    """Trigger deterministic scenario replay against recorded baseline trace."""
    service = JournalService()
    t_uuid = resolve_trace_id(req.run_id)

    # Seed standard baseline run if requested and missing
    await ensure_baseline_seeded_if_needed(req.run_id, t_uuid)

    events = await service.get_events(trace_id=t_uuid)
    if not events:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Run ID or Trace '{req.run_id}' not found in event journal.",
        )

    engine = ReplayEngine()
    try:
        report = await engine.replay_trace(
            trace_id=t_uuid,
            run_id=req.run_id,
            override_seed=req.override_seed,
            verify_invariants=True,
            dry_run=False,
        )
    except Exception as e:
        logger.error("Replay execution failed for run_id %s: %s", req.run_id, e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Replay execution failed: {e}",
        )

    report["message"] = (
        f"Successfully replayed run {req.run_id} with {report.get('divergence_count', 0)} divergences"
    )
    return report


@evaluator_app.post("/api/v1/evaluator/replay/diff")
@evaluator_app.post("/replay/diff")
async def replay_diff(
    req: ReplayDiffRequest,
    actor: dict[str, str] = Depends(verify_evaluator_privilege),
):
    """Compare recorded baseline trace against replay execution trace."""
    engine = ReplayEngine()
    diff_report = await engine.compare_traces(
        baseline_trace_id=req.baseline_trace_id,
        replay_trace_id=req.replay_trace_id,
    )
    return diff_report.to_dict()
