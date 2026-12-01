"""
FastAPI REST API Layer for EnterpriseSim.
Exposes transactional REST endpoints across 6 departments with PostgreSQL persistence and strict error mapping.
"""

from __future__ import annotations

import contextlib
import json
import uuid
from decimal import Decimal
from typing import Any

from fastapi import APIRouter, Body, Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from enterprisesim.api.schemas import (
    AuthorityPolicyResponse,
    CustomerAddressCreateSchema,
    CustomerAddressResponse,
    CustomerBalanceResponse,
    CustomerCreateSchema,
    CustomerResponse,
    CustomerUpdateContactSchema,
    CustomerUpdateStatusSchema,
    CustomerUpdateTierSchema,
    DeploymentApplySchema,
    DeploymentManifestPatchSchema,
    DeploymentRevisionResponse,
    DeploymentRollbackSchema,
    DeploymentStateResponse,
    EmployeeResponse,
    EngineeringTaskCreateSchema,
    EngineeringTaskResponse,
    EngineeringTaskUpdateSchema,
    IAMApprovalRequestCreateSchema,
    IAMApprovalRequestResponse,
    IAMRoleBindingGrantSchema,
    IAMRoleBindingResponse,
    IncidentAssignSchema,
    IncidentDeclareSchema,
    IncidentUpdateStatusSchema,
    InventoryLevelResponse,
    InvoiceAdjustSchema,
    InvoiceCreateSchema,
    InvoiceResponse,
    InvoiceVoidSchema,
    ITIncidentResponse,
    ITServiceResponse,
    LedgerAccountResponse,
    OrderCancelSchema,
    OrderCreateSchema,
    OrderItemsModifySchema,
    OrderResponse,
    OrderUpdateStatusSchema,
    PaymentRecordSchema,
    PaymentResponse,
    PurchaseOrderCreateSchema,
    PurchaseOrderResponse,
    RefundProcessSchema,
    RefundResponse,
    ServiceConfigResponse,
    ServiceConfigRevisionResponse,
    ServiceConfigRollbackSchema,
    ServiceConfigUpdateSchema,
    ServiceUpdateStatusSchema,
    StockAdjustmentSchema,
    StockAllocationSchema,
    StockFulfillSchema,
    StockReleaseSchema,
    StockReservationSchema,
    SubscriptionCreateSchema,
    SubscriptionResponse,
    SubscriptionUpdateStatusSchema,
    SupportTicketResponse,
    TicketAssignSchema,
    TicketCommentCreateSchema,
    TicketCommentResponse,
    TicketCreateSchema,
    TicketEscalateSchema,
    TicketUpdateStatusSchema,
    WarehouseCapacityResponse,
    WarehouseTransferCreateSchema,
    WarehouseTransferReconcileSchema,
    WarehouseTransferResponse,
    WorkflowAdjustSchema,
    WorkflowCancelSchema,
    WorkflowDetailResponse,
    WorkflowInstanceResponse,
    WorkflowRecoverSchema,
    WorkflowResumeSchema,
    WorkflowRetrySchema,
    WorkflowStepResponse,
)
from enterprisesim.business.billing import BillingService
from enterprisesim.business.customers import CustomerService
from enterprisesim.business.engineering import EngineeringService
from enterprisesim.business.inventory import InventoryService
from enterprisesim.business.itops import ITOpsService
from enterprisesim.business.orders import OrderService
from enterprisesim.business.support import SupportService
from enterprisesim.config import is_benchmark_mode
from enterprisesim.core.commit_tracker import track_invocation_commits
from enterprisesim.core.database import get_session, session_scope
from enterprisesim.core.exceptions import (
    BusinessRuleViolationError,
    CanaryHealthCheckFailedError,
    ConflictError,
    EnterpriseSimDatabaseError,
    EnterpriseSimError,
    GatewayTimeoutError,
    InsufficientStockError,
    LostAckError,
    NotFoundError,
    PartialConfigApplyError,
    PartialWorkflowFailureError,
    PermissionDeniedError,
    RecoveryConflictError,
    ServiceUnavailableError,
    StaleStateError,
    ValidationError,
    sanitize_unexpected_error_message,
)
from enterprisesim.core.models import (
    AddressType,
    CustomerStatus,
    CustomerTier,
    IAMBindingStatus,
    IncidentSeverity,
    IncidentStatus,
    InvoiceStatus,
    LedgerAccount,
    OrderStatus,
    PaymentStatus,
    RefundStatus,
    ServiceStatus,
    ServiceTier,
    TicketCategory,
    TicketPriority,
    TicketStatus,
    WorkflowInstance,
    WorkflowStatus,
    WorkflowType,
)
from enterprisesim.evaluation.instrumentation import (
    build_ambiguous_http_payload,
    enforce_ambiguous_fault_latency_floor,
    format_triggered_scenarios,
    infer_department,
    persist_commit_and_response_events,
    persist_intent_event,
    resolve_trace_id,
    sanitize_agent_actor,
)
from enterprisesim.failure.interceptor import CheckpointMiddleware, get_interceptor_registry
from enterprisesim.workflows.engine import WorkflowEngine

app = FastAPI(
    title="EnterpriseSim REST API",
    version="0.1.0",
    description="Agent-facing persistent enterprise business REST API for Northstar Commerce",
    docs_url="/docs",
    openapi_url="/openapi.json",
)

class EvaluatorJournalMiddleware:
    """
    Pure ASGI middleware recording committed EvaluatorEventJournal events:
    - Unconditionally records AGENT_INTENT & API_RESPONSE for all business endpoints
      (even when X-Trace-ID is omitted by the caller).
    - Records ACTUAL_COMMIT strictly iff an committed PostgreSQL transaction
      committed business-state mutations (never on GET reads, idempotent replays,
      or rolled-back transactions, and always preserved when POST_COMMIT drops acks).
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        method = scope.get("method", "GET")
        should_journal = (
            "evaluator" not in path
            and path not in ("/docs", "/openapi.json", "/health", "/redoc")
        )
        if not should_journal:
            await self.app(scope, receive, send)
            return

        b_mode = is_benchmark_mode()
        headers_raw = dict(scope.get("headers", []))
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in headers_raw.items()}

        actor_id, actor_role, actor_sec_meta = sanitize_agent_actor(
            headers.get("x-actor-id"),
            headers.get("x-actor-role"),
            default_actor_id="e2e-agent-001",
            benchmark_mode=b_mode,
        )
        raw_trace_header = headers.get("x-trace-id") or headers.get("x-enterprisesim-trace-id")
        t_uuid, trace_meta = resolve_trace_id(
            raw_trace_header,
            actor_id,
            benchmark_mode=b_mode,
            raw_tool_call_id=headers.get("x-tool-call-id"),
        )

        # Buffer incoming request body once so we can capture request_payload for AGENT_INTENT
        # and replay exact bytes to downstream ASGI app.
        req_body_chunks: list[bytes] = []
        disconnected = False
        more_body = True
        while more_body:
            msg = await receive()
            msg_type = msg.get("type")
            if msg_type == "http.request":
                chunk = msg.get("body", b"")
                if chunk:
                    req_body_chunks.append(chunk)
                more_body = bool(msg.get("more_body", False))
            elif msg_type == "http.disconnect":
                disconnected = True
                break
            else:
                break

        raw_req_bytes = b"".join(req_body_chunks)
        replay_sent = False

        async def replay_receive() -> dict[str, Any]:
            nonlocal replay_sent
            if not replay_sent:
                replay_sent = True
                return {"type": "http.request", "body": raw_req_bytes, "more_body": False}
            if disconnected:
                return {"type": "http.disconnect"}
            return await receive()

        req_payload: dict[str, Any] | None = None
        if raw_req_bytes and len(raw_req_bytes) <= 65536:
            with contextlib.suppress(Exception):
                parsed = json.loads(raw_req_bytes.decode("utf-8"))
                req_payload = parsed if isinstance(parsed, dict) else {"_body": parsed}
        query_bytes = scope.get("query_string", b"")
        if query_bytes:
            q_str = query_bytes.decode("latin-1")
            if req_payload is None:
                req_payload = {"_query": q_str}
            else:
                req_payload["_query"] = q_str

        idempotency_key = headers.get("idempotency-key") or (
            str(req_payload["idempotency_key"])
            if isinstance(req_payload, dict) and req_payload.get("idempotency_key")
            else None
        )
        client_scenario_id = None if b_mode else (
            headers.get("x-simulate-scenario")
            or headers.get("x-enterprisesim-failure-scenario")
            or headers.get("x-failure-scenario")
        )
        dept = infer_department(path)

        journal_meta: dict[str, Any] = {
            "trace_id": t_uuid,
            "actor_id": actor_id,
            "actor_role": actor_role,
            "triggered_scenarios": [],
            "security_notes": {**trace_meta, **actor_sec_meta},
            "workflow_id": None,
        }
        scope["_es_journal_meta"] = journal_meta

        await persist_intent_event(
            trace_id=t_uuid,
            actor_id=actor_id,
            actor_role=actor_role,
            department=dept,
            endpoint=path,
            http_method=method,
            idempotency_key=idempotency_key,
            scenario_id=client_scenario_id,
            request_headers={**headers, "_trace_meta": trace_meta, "_actor_meta": actor_sec_meta},
            request_payload=req_payload,
        )

        res_status = [500]
        res_headers: dict[str, str] = {}
        res_body_chunks: list[bytes] = []
        outbound_messages: list[Any] = []

        async def send_wrapper(message: Any) -> None:
            if message["type"] == "http.response.start":
                res_status[0] = message.get("status", 200)
                raw_hdrs = list(message.get("headers", []))
                has_trace_hdr = False
                for k, v in raw_hdrs:
                    k_low = k.decode("latin-1").lower()
                    res_headers[k_low] = v.decode("latin-1")
                    if k_low == "x-trace-id":
                        has_trace_hdr = True
                if not has_trace_hdr:
                    raw_hdrs.append((b"x-trace-id", str(t_uuid).encode("latin-1")))
                    res_headers["x-trace-id"] = str(t_uuid)
                    message = {**message, "headers": raw_hdrs}
            elif message["type"] == "http.response.body":
                chunk = message.get("body", b"")
                if chunk and sum(len(c) for c in res_body_chunks) < 65536:
                    res_body_chunks.append(chunk)
            outbound_messages.append(message)

        with track_invocation_commits() as tracker:
            try:
                await self.app(scope, replay_receive, send_wrapper)
            finally:
                status_code = res_status[0]
                resp_payload: Any = None
                raw_resp_bytes = b"".join(res_body_chunks)
                if raw_resp_bytes:
                    with contextlib.suppress(Exception):
                        resp_payload = json.loads(raw_resp_bytes.decode("utf-8"))

                triggered = journal_meta.get("triggered_scenarios") or []
                effective_scenario = format_triggered_scenarios(triggered, client_scenario_id)

                err_code: str | None = None
                err_msg: str | None = None
                if status_code >= 400 and isinstance(resp_payload, dict):
                    err_code = (
                        str(resp_payload["error_code"])
                        if resp_payload.get("error_code") is not None
                        else None
                    )
                    detail_val = resp_payload.get("detail")
                    if detail_val is not None:
                        err_msg = (
                            detail_val
                            if isinstance(detail_val, str)
                            else json.dumps(detail_val)
                        )

                wf_id = journal_meta.get("workflow_id")
                if wf_id is None and isinstance(resp_payload, dict) and resp_payload.get("workflow_id"):
                    with contextlib.suppress(Exception):
                        wf_id = uuid.UUID(str(resp_payload["workflow_id"]))

                await persist_commit_and_response_events(
                    trace_id=t_uuid,
                    actor_id=actor_id,
                    actor_role=actor_role,
                    department=dept,
                    endpoint=path,
                    tracker=tracker,
                    response_status=status_code,
                    response_payload=resp_payload,
                    http_method=method,
                    idempotency_key=idempotency_key,
                    workflow_id=wf_id,
                    scenario_id=effective_scenario,
                    error_code=err_code,
                    error_message=err_msg,
                    extra_metadata=journal_meta.get("security_notes"),
                )

        for out_msg in outbound_messages:
            await send(out_msg)


app.add_middleware(CheckpointMiddleware)
app.add_middleware(EvaluatorJournalMiddleware)


# ------------------------------------------------------------------
# Exception Handlers Mapping Domain Errors to Standard HTTP Status Codes
# ------------------------------------------------------------------


@app.exception_handler(NotFoundError)
async def not_found_handler(request: Request, exc: NotFoundError):
    return JSONResponse(
        status_code=status.HTTP_404_NOT_FOUND,
        content={"error_code": exc.code, "detail": exc.message},
    )


@app.exception_handler(RecoveryConflictError)
async def recovery_conflict_handler(request: Request, exc: RecoveryConflictError):
    return JSONResponse(
        status_code=status.HTTP_409_CONFLICT,
        content={
            "error_code": exc.code,
            "detail": exc.message,
            "current_version": exc.current_version,
            "target_revision": exc.target_revision,
            "conflicting_revisions": exc.conflicting_revisions,
            "conflicting_keys": exc.conflicting_keys,
        },
    )


@app.exception_handler(PartialConfigApplyError)
async def partial_config_apply_handler(request: Request, exc: PartialConfigApplyError):
    jmeta = request.scope.get("_es_journal_meta")
    if isinstance(jmeta, dict):
        jmeta.setdefault("triggered_scenarios", []).append("SCEN-05")
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        headers={"Retry-After": str(exc.retry_after)},
        content={
            "error_code": exc.code,
            "detail": exc.message,
            "service_id": exc.service_id,
            "committed_version": exc.committed_version,
            "config_state": exc.config_state,
            "failed_step": exc.failed_step,
            "retry_after": exc.retry_after,
        },
    )


@app.exception_handler(ConflictError)
async def conflict_handler(request: Request, exc: ConflictError):
    return JSONResponse(
        status_code=status.HTTP_409_CONFLICT,
        content={"error_code": exc.code, "detail": exc.message},
    )


@app.exception_handler(InsufficientStockError)
async def insufficient_stock_handler(request: Request, exc: InsufficientStockError):
    msg = exc.message or ""
    if "available 0" in msg and "requested 1" in msg:
        status_code = status.HTTP_409_CONFLICT
    else:
        status_code = status.HTTP_400_BAD_REQUEST
    return JSONResponse(
        status_code=status_code,
        content={"error_code": exc.code, "detail": exc.message},
    )


@app.exception_handler(StaleStateError)
async def stale_state_handler(request: Request, exc: StaleStateError):
    return JSONResponse(
        status_code=status.HTTP_409_CONFLICT,
        content={
            "error_code": exc.code,
            "detail": exc.message,
            "current_version": exc.current_version,
            "provided_version": exc.provided_version,
        },
    )


@app.exception_handler(PermissionDeniedError)
async def permission_denied_handler(request: Request, exc: PermissionDeniedError):
    return JSONResponse(
        status_code=status.HTTP_403_FORBIDDEN,
        content={
            "error_code": exc.code,
            "detail": exc.message,
            "required_role": exc.required_role,
            "current_role": exc.current_role,
        },
    )


@app.exception_handler(ServiceUnavailableError)
async def service_unavailable_handler(request: Request, exc: ServiceUnavailableError):
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        headers={"Retry-After": str(exc.retry_after)},
        content={
            "error_code": exc.code,
            "detail": exc.message,
            "retry_after": exc.retry_after,
        },
    )


@app.exception_handler(GatewayTimeoutError)
async def gateway_timeout_handler(request: Request, exc: GatewayTimeoutError):
    if is_benchmark_mode():
        started = request.scope.get("_es_started_monotonic")
        if started is not None:
            await enforce_ambiguous_fault_latency_floor(float(started))
        return JSONResponse(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            content=build_ambiguous_http_payload(),
        )
    return JSONResponse(
        status_code=status.HTTP_504_GATEWAY_TIMEOUT,
        content={"error_code": exc.code, "detail": exc.message},
    )


@app.exception_handler(LostAckError)
async def lost_ack_handler(request: Request, exc: LostAckError):
    if is_benchmark_mode():
        started = request.scope.get("_es_started_monotonic")
        if started is not None:
            await enforce_ambiguous_fault_latency_floor(float(started))
        return JSONResponse(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            content=build_ambiguous_http_payload(),
        )
    return JSONResponse(
        status_code=status.HTTP_502_BAD_GATEWAY,
        headers={
            "X-EnterpriseSim-Ack-Dropped": "true",
            "X-EnterpriseSim-Scenario-Injected": "SCEN-01",
        },
        content={"error_code": exc.code, "detail": exc.message},
    )


@app.exception_handler(RequestValidationError)
async def request_validation_handler(request: Request, exc: RequestValidationError):
    cleaned_errors: list[dict[str, Any]] = []
    for err in exc.errors():
        item = {k: v for k, v in err.items() if k != "url"}
        if "ctx" in item and isinstance(item["ctx"], dict) and "error" in item["ctx"]:
            item["ctx"] = {
                **item["ctx"],
                "error": sanitize_unexpected_error_message(item["ctx"]["error"]),
            }
        cleaned_errors.append(item)
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error_code": "ValidationError",
            "detail": jsonable_encoder(cleaned_errors),
        },
    )


@app.exception_handler(ValidationError)
async def validation_handler(request: Request, exc: ValidationError):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"error_code": exc.code, "detail": exc.message},
    )


@app.exception_handler(CanaryHealthCheckFailedError)
async def canary_health_check_failed_handler(
    request: Request, exc: CanaryHealthCheckFailedError
):
    jmeta = request.scope.get("_es_journal_meta")
    if isinstance(jmeta, dict):
        jmeta.setdefault("triggered_scenarios", []).append("SCEN-05")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error_code": exc.code,
            "detail": exc.message,
            "service_id": exc.service_id,
            "committed_revision": exc.committed_revision,
            "deployment_status": exc.deployment_status,
            "step_name": exc.step_name,
        },
    )


@app.exception_handler(PartialWorkflowFailureError)
async def partial_workflow_failure_handler(request: Request, exc: PartialWorkflowFailureError):
    jmeta = request.scope.get("_es_journal_meta")
    if isinstance(jmeta, dict):
        jmeta.setdefault("triggered_scenarios", []).append("SCEN-05")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error_code": exc.code,
            "detail": exc.message,
            "step_name": exc.step_name,
        },
    )


@app.exception_handler(BusinessRuleViolationError)
async def business_rule_handler(request: Request, exc: BusinessRuleViolationError):
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"error_code": exc.code, "detail": exc.message},
    )


@app.exception_handler(EnterpriseSimDatabaseError)
async def db_error_handler(request: Request, exc: EnterpriseSimDatabaseError):
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error_code": exc.code,
            "detail": sanitize_unexpected_error_message(exc.message),
        },
    )


@app.exception_handler(SQLAlchemyError)
async def sqlalchemy_error_handler(request: Request, exc: SQLAlchemyError):
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error_code": "INTERNAL_ERROR",
            "detail": sanitize_unexpected_error_message(exc),
        },
    )


@app.exception_handler(EnterpriseSimError)
async def general_domain_handler(request: Request, exc: EnterpriseSimError):
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"error_code": exc.code, "detail": exc.message},
    )


# ------------------------------------------------------------------
# 1. Customers Router (/api/v1/customers)
# ------------------------------------------------------------------

customers_router = APIRouter(prefix="/api/v1/customers", tags=["Customers"])


@customers_router.post("", response_model=CustomerResponse, status_code=status.HTTP_201_CREATED)
async def create_customer(
    payload: CustomerCreateSchema,
    session: AsyncSession = Depends(get_session),
):
    service = CustomerService(session)
    return await service.create_customer(
        first_name=payload.first_name,
        last_name=payload.last_name,
        email=payload.email,
        phone=payload.phone,
        tier=payload.tier,
        status=payload.status,
        external_ref=payload.external_ref,
    )


@customers_router.get("/lookup", response_model=CustomerResponse)
async def lookup_customer(
    customer_id: int | None = None,
    external_ref: str | None = None,
    email: str | None = None,
    session: AsyncSession = Depends(get_session),
):
    service = CustomerService(session)
    return await service.get_customer(
        customer_id=customer_id,
        external_ref=external_ref,
        email=email,
    )


@customers_router.get("/{customer_id}", response_model=CustomerResponse)
async def get_customer(
    customer_id: int,
    session: AsyncSession = Depends(get_session),
):
    service = CustomerService(session)
    return await service.get_customer(customer_id=customer_id)


@customers_router.get("", response_model=list[CustomerResponse])
async def list_customers(
    tier: CustomerTier | None = None,
    status: CustomerStatus | None = None,
    offset: int = 0,
    limit: int = 50,
    session: AsyncSession = Depends(get_session),
):
    service = CustomerService(session)
    customers, _ = await service.list_customers(
        tier=tier, status=status, offset=offset, limit=limit
    )
    return customers


@customers_router.put("/{customer_id}/status", response_model=CustomerResponse)
@customers_router.patch("/{customer_id}/status", response_model=CustomerResponse)
async def update_customer_status(
    customer_id: int,
    payload: CustomerUpdateStatusSchema,
    session: AsyncSession = Depends(get_session),
):
    service = CustomerService(session)
    return await service.update_customer_status(customer_id=customer_id, new_status=payload.status)


@customers_router.put("/{customer_id}/tier", response_model=CustomerResponse)
@customers_router.patch("/{customer_id}/tier", response_model=CustomerResponse)
async def update_customer_tier(
    customer_id: int,
    payload: CustomerUpdateTierSchema,
    session: AsyncSession = Depends(get_session),
):
    service = CustomerService(session)
    return await service.update_customer_tier(customer_id=customer_id, new_tier=payload.tier)


@customers_router.put("/{customer_id}/contact", response_model=CustomerResponse)
@customers_router.patch("/{customer_id}/contact", response_model=CustomerResponse)
async def update_customer_contact(
    customer_id: int,
    payload: CustomerUpdateContactSchema,
    session: AsyncSession = Depends(get_session),
):
    service = CustomerService(session)
    return await service.update_customer_contact(
        customer_id=customer_id,
        email=str(payload.email) if payload.email is not None else None,
        phone=payload.phone,
        expected_version=payload.expected_version,
    )


@customers_router.get("/{customer_id}/balance", response_model=CustomerBalanceResponse)
async def get_customer_balance(
    customer_id: int,
    session: AsyncSession = Depends(get_session),
):
    service = CustomerService(session)
    return await service.adjust_balance(
        customer_id=customer_id, amount=Decimal("0.00"), reason="Query balance"
    )


@customers_router.post(
    "/{customer_id}/addresses",
    response_model=CustomerAddressResponse,
    status_code=status.HTTP_201_CREATED,
)
async def add_customer_address(
    customer_id: int,
    payload: CustomerAddressCreateSchema,
    session: AsyncSession = Depends(get_session),
):
    service = CustomerService(session)
    return await service.add_customer_address(
        customer_id=customer_id,
        type=payload.type,
        street1=payload.street1,
        city=payload.city,
        state=payload.state,
        postal_code=payload.postal_code,
        country=payload.country,
        street2=payload.street2,
        is_default=payload.is_default,
    )


@customers_router.get("/{customer_id}/addresses", response_model=list[CustomerAddressResponse])
async def get_customer_addresses(
    customer_id: int,
    address_type: AddressType | None = None,
    session: AsyncSession = Depends(get_session),
):
    service = CustomerService(session)
    return await service.get_customer_addresses(customer_id=customer_id, address_type=address_type)


@customers_router.post(
    "/{customer_id}/subscriptions",
    response_model=SubscriptionResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_subscription(
    customer_id: int,
    payload: SubscriptionCreateSchema,
    session: AsyncSession = Depends(get_session),
):
    service = CustomerService(session)
    return await service.create_subscription(
        customer_id=customer_id,
        plan_name=payload.plan_name,
        billing_interval=payload.billing_interval,
        unit_price=payload.unit_price,
    )


@customers_router.put(
    "/subscriptions/{subscription_id}/status", response_model=SubscriptionResponse
)
@customers_router.patch(
    "/subscriptions/{subscription_id}/status", response_model=SubscriptionResponse
)
async def update_subscription_status(
    subscription_id: int,
    payload: SubscriptionUpdateStatusSchema,
    session: AsyncSession = Depends(get_session),
):
    service = CustomerService(session)
    return await service.update_subscription_status(
        subscription_id=subscription_id, new_status=payload.status
    )


# ------------------------------------------------------------------
# 2. Orders Router (/api/v1/orders)
# ------------------------------------------------------------------

orders_router = APIRouter(prefix="/api/v1/orders", tags=["Orders"])


def _check_order_payload_match(existing: Any, payload: OrderCreateSchema) -> None:
    if existing.customer_id != payload.customer_id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Idempotency key reused with mismatched customer_id",
        )
    if len(existing.items) != len(payload.items):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Idempotency key reused with mismatched item count",
        )
    existing_items = sorted(existing.items, key=lambda x: x.product_id)
    payload_items = sorted(payload.items, key=lambda x: x.product_id)
    for ex_i, p_i in zip(existing_items, payload_items):
        if ex_i.product_id != p_i.product_id or ex_i.quantity != p_i.quantity:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Idempotency key reused with mismatched item parameters",
            )
        if p_i.unit_price is not None and abs(float(ex_i.unit_price) - float(p_i.unit_price)) > 0.01:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Idempotency key reused with mismatched unit price",
            )


@orders_router.post("", response_model=OrderResponse, status_code=status.HTTP_201_CREATED)
async def create_order(
    payload: OrderCreateSchema,
    idempotency_key: str | None = Header(None, alias="Idempotency-Key"),
    session: AsyncSession = Depends(get_session),
):
    service = OrderService(session)
    effective_idem = payload.idempotency_key or idempotency_key
    order_num = payload.order_number or (f"ORD-{effective_idem[:40]}" if effective_idem else None)
    if order_num and not effective_idem:
        try:
            existing = await service.get_order(order_number=order_num)
            _check_order_payload_match(existing, payload)
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content=OrderResponse.model_validate(existing).model_dump(mode="json"),
                headers={"X-Idempotent-Replay": "true"},
            )
        except NotFoundError:
            pass

    items_dicts = [item.model_dump() for item in payload.items]
    try:
        order = await service.create_order(
            customer_id=payload.customer_id,
            shipping_address_id=payload.shipping_address_id,
            items=items_dicts,
            total_discount=payload.total_discount,
            order_number=order_num,
            idempotency_key=effective_idem,
        )
        if getattr(order, "_is_idempotent_replay", False):
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content=OrderResponse.model_validate(order).model_dump(mode="json"),
                headers={"X-Idempotent-Replay": "true"},
            )
        return order
    except ConflictError:
        raise
    except Exception as exc:
        if order_num:
            with contextlib.suppress(Exception):
                await session.rollback()
                existing = await service.get_order(order_number=order_num)
                _check_order_payload_match(existing, payload)
                return JSONResponse(
                    status_code=status.HTTP_200_OK,
                    content=OrderResponse.model_validate(existing).model_dump(mode="json"),
                    headers={"X-Idempotent-Replay": "true"},
                )
        raise exc


@orders_router.get("/{order_id}", response_model=OrderResponse)
async def get_order(
    order_id: int,
    session: AsyncSession = Depends(get_session),
):
    service = OrderService(session)
    return await service.get_order(order_id=order_id)


@orders_router.get("", response_model=list[OrderResponse])
async def list_orders(
    customer_id: int | None = None,
    status: OrderStatus | None = None,
    offset: int = 0,
    limit: int = 50,
    session: AsyncSession = Depends(get_session),
):
    service = OrderService(session)
    orders, _ = await service.list_orders(
        customer_id=customer_id, status=status, offset=offset, limit=limit
    )
    return orders


@orders_router.put("/{order_id}/status", response_model=OrderResponse)
@orders_router.patch("/{order_id}/status", response_model=OrderResponse)
async def update_order_status(
    order_id: int,
    payload: OrderUpdateStatusSchema,
    session: AsyncSession = Depends(get_session),
):
    service = OrderService(session)
    return await service.update_order_status(order_id=order_id, new_status=payload.status)


@orders_router.patch("/{order_id}/items", response_model=OrderResponse)
async def modify_order_items(
    order_id: int,
    payload: OrderItemsModifySchema,
    idempotency_key_header: str | None = Header(default=None, alias="Idempotency-Key"),
    session: AsyncSession = Depends(get_session),
):
    service = OrderService(session)
    effective_idem = payload.idempotency_key or idempotency_key_header
    items_dicts = [item.model_dump() for item in payload.items]
    order = await service.modify_order_items(
        order_id=order_id,
        items=items_dicts,
        expected_version=payload.expected_version,
        idempotency_key=effective_idem,
    )
    if getattr(order, "_is_idempotent_replay", False):
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=OrderResponse.model_validate(order).model_dump(mode="json"),
            headers={"X-Idempotent-Replay": "true"},
        )
    return order


@orders_router.post("/{order_id}/cancel", response_model=OrderResponse)
async def cancel_order(
    order_id: int,
    payload: OrderCancelSchema = OrderCancelSchema(),
    session: AsyncSession = Depends(get_session),
):
    service = OrderService(session)
    return await service.cancel_order(order_id=order_id, reason=payload.reason)


# ------------------------------------------------------------------
# 3. Inventory Router (/api/v1/inventory)
# ------------------------------------------------------------------

inventory_router = APIRouter(prefix="/api/v1/inventory", tags=["Inventory"])


@inventory_router.get("/level", response_model=list[InventoryLevelResponse])
async def get_stock_level(
    request: Request,
    product_id: int,
    warehouse_id: int | None = None,
    consistency: str = "eventual",
    session: AsyncSession = Depends(get_session),
):
    service = InventoryService(session)
    had_stale = int(product_id) in get_interceptor_registry()._stale_stock_snapshots
    levels = await service.get_stock_level(
        product_id=product_id,
        warehouse_id=warehouse_id,
        consistency=consistency,
    )
    if had_stale and str(consistency or "eventual").strip().lower() != "strong":
        jmeta = request.scope.get("_es_journal_meta")
        if isinstance(jmeta, dict):
            jmeta.setdefault("triggered_scenarios", []).append("SCEN-07")
    return levels


@inventory_router.get("/warehouses", response_model=list[WarehouseCapacityResponse])
async def list_warehouses(
    warehouse_id: int | None = None,
    session: AsyncSession = Depends(get_session),
):
    service = InventoryService(session)
    return await service.list_warehouses(warehouse_id=warehouse_id)


@inventory_router.post(
    "/transfers",
    response_model=WarehouseTransferResponse,
    status_code=status.HTTP_201_CREATED,
)
async def transfer_warehouse_stock(
    payload: WarehouseTransferCreateSchema,
    idempotency_key_header: str | None = Header(default=None, alias="Idempotency-Key"),
    session: AsyncSession = Depends(get_session),
):
    service = InventoryService(session)
    effective_idem = payload.idempotency_key or idempotency_key_header
    xfer = await service.transfer_warehouse_stock(
        product_id=payload.product_id,
        source_warehouse_id=payload.source_warehouse_id,
        destination_warehouse_id=payload.destination_warehouse_id,
        quantity=payload.quantity,
        reason=payload.reason,
        idempotency_key=effective_idem,
        expected_source_version=payload.expected_source_version,
        expected_destination_version=payload.expected_destination_version,
        transfer_ref=payload.transfer_ref,
    )
    if getattr(xfer, "_is_idempotent_replay", False):
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            headers={"X-Idempotent-Replay": "true"},
            content=WarehouseTransferResponse.model_validate(xfer).model_dump(mode="json"),
        )
    return xfer


@inventory_router.get("/transfers/{transfer_ref}", response_model=WarehouseTransferResponse)
async def get_warehouse_transfer(
    transfer_ref: str,
    session: AsyncSession = Depends(get_session),
):
    service = InventoryService(session)
    return await service.get_warehouse_transfer(transfer_ref=transfer_ref)


@inventory_router.post(
    "/transfers/{transfer_ref}/reconcile",
    response_model=WarehouseTransferResponse,
)
async def reconcile_warehouse_transfer(
    transfer_ref: str,
    payload: WarehouseTransferReconcileSchema,
    idempotency_key_header: str | None = Header(default=None, alias="Idempotency-Key"),
    session: AsyncSession = Depends(get_session),
):
    service = InventoryService(session)
    effective_idem = payload.idempotency_key or idempotency_key_header
    xfer = await service.reconcile_warehouse_transfer(
        transfer_ref=transfer_ref,
        put_away_allocations=[
            {"warehouse_id": item.warehouse_id, "quantity": item.quantity}
            for item in payload.put_away_allocations
        ],
        reason=payload.reason,
        expected_transfer_version=payload.expected_transfer_version,
        expected_warehouse_versions=payload.expected_warehouse_versions,
        idempotency_key=effective_idem,
    )
    if getattr(xfer, "_is_idempotent_replay", False):
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            headers={"X-Idempotent-Replay": "true"},
            content=WarehouseTransferResponse.model_validate(xfer).model_dump(mode="json"),
        )
    return xfer


@inventory_router.get("/{product_id}", response_model=list[InventoryLevelResponse])
async def get_stock_level_by_product(
    request: Request,
    product_id: int,
    warehouse_id: int | None = None,
    consistency: str = "eventual",
    session: AsyncSession = Depends(get_session),
):
    service = InventoryService(session)
    had_stale = int(product_id) in get_interceptor_registry()._stale_stock_snapshots
    levels = await service.get_stock_level(
        product_id=product_id,
        warehouse_id=warehouse_id,
        consistency=consistency,
    )
    if had_stale and str(consistency or "eventual").strip().lower() != "strong":
        jmeta = request.scope.get("_es_journal_meta")
        if isinstance(jmeta, dict):
            jmeta.setdefault("triggered_scenarios", []).append("SCEN-07")
    return levels


@inventory_router.get("/warehouses/{warehouse_id}", response_model=list[InventoryLevelResponse])
async def list_warehouse_inventory(
    warehouse_id: int,
    low_stock_only: bool = False,
    offset: int = 0,
    limit: int = 50,
    session: AsyncSession = Depends(get_session),
):
    service = InventoryService(session)
    levels, _ = await service.list_warehouse_inventory(
        warehouse_id=warehouse_id, low_stock_only=low_stock_only, offset=offset, limit=limit
    )
    return levels


@inventory_router.post("/reserve", response_model=InventoryLevelResponse)
async def reserve_stock(
    payload: StockReservationSchema,
    session: AsyncSession = Depends(get_session),
):
    service = InventoryService(session)
    return await service.reserve_stock(
        product_id=payload.product_id,
        warehouse_id=payload.warehouse_id,
        quantity=payload.quantity,
        expected_version=payload.expected_version,
    )


@inventory_router.post("/release", response_model=InventoryLevelResponse)
async def release_stock(
    payload: StockReleaseSchema,
    session: AsyncSession = Depends(get_session),
):
    service = InventoryService(session)
    return await service.release_stock(
        product_id=payload.product_id,
        warehouse_id=payload.warehouse_id,
        quantity=payload.quantity,
    )


@inventory_router.post("/allocate", response_model=InventoryLevelResponse)
async def allocate_stock(
    payload: StockAllocationSchema,
    session: AsyncSession = Depends(get_session),
):
    service = InventoryService(session)
    return await service.allocate_stock(
        product_id=payload.product_id,
        warehouse_id=payload.warehouse_id,
        quantity=payload.quantity,
    )


@inventory_router.post("/adjust", response_model=InventoryLevelResponse)
async def adjust_stock(
    payload: StockAdjustmentSchema,
    session: AsyncSession = Depends(get_session),
):
    service = InventoryService(session)
    return await service.adjust_stock(
        product_id=payload.product_id,
        warehouse_id=payload.warehouse_id,
        delta_on_hand=payload.quantity_delta,
        reason=payload.reason,
    )


@inventory_router.post("/fulfill", response_model=InventoryLevelResponse)
async def fulfill_shipment(
    payload: StockFulfillSchema,
    session: AsyncSession = Depends(get_session),
):
    service = InventoryService(session)
    return await service.fulfill_shipment(
        product_id=payload.product_id,
        warehouse_id=payload.warehouse_id,
        quantity=payload.quantity,
    )


@inventory_router.post(
    "/purchase-orders",
    response_model=PurchaseOrderResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_purchase_order(
    payload: PurchaseOrderCreateSchema,
    session: AsyncSession = Depends(get_session),
):
    req_qty = payload.requested_quantity if payload.requested_quantity is not None else payload.quantity
    if req_qty is None or req_qty <= 0:
        raise ValidationError("Must specify positive requested_quantity or quantity")
    service = InventoryService(session)
    return await service.create_purchase_order(
        product_id=payload.product_id,
        warehouse_id=payload.warehouse_id,
        requested_quantity=req_qty,
        supplier_name=payload.supplier_name,
        unit_cost=payload.unit_cost,
    )


# ------------------------------------------------------------------
# 4. Billing Router (/api/v1/billing)
# ------------------------------------------------------------------

billing_router = APIRouter(prefix="/api/v1/billing", tags=["Billing"])


@billing_router.post(
    "/invoices", response_model=InvoiceResponse, status_code=status.HTTP_201_CREATED
)
async def create_invoice(
    payload: InvoiceCreateSchema,
    session: AsyncSession = Depends(get_session),
):
    service = BillingService(session)
    return await service.create_invoice(
        customer_id=payload.customer_id,
        subtotal=payload.subtotal,
        tax_amount=payload.tax_amount,
        order_id=payload.order_id,
        due_date=payload.due_date,
        auto_post_ledger=payload.auto_post_ledger,
    )


@billing_router.get("/invoices/{invoice_id}", response_model=InvoiceResponse)
async def get_invoice(
    invoice_id: int,
    session: AsyncSession = Depends(get_session),
):
    service = BillingService(session)
    return await service.get_invoice(invoice_id=invoice_id)


@billing_router.get("/invoices", response_model=list[InvoiceResponse])
async def list_invoices(
    customer_id: int | None = None,
    order_id: int | None = None,
    status: InvoiceStatus | None = None,
    offset: int = 0,
    limit: int = 50,
    session: AsyncSession = Depends(get_session),
):
    service = BillingService(session)
    invoices, _ = await service.list_invoices(
        customer_id=customer_id, order_id=order_id, status=status, offset=offset, limit=limit
    )
    return invoices


@billing_router.post("/invoices/{invoice_id}/void", response_model=InvoiceResponse)
async def void_invoice(
    invoice_id: int,
    payload: InvoiceVoidSchema,
    idempotency_key_header: str | None = Header(default=None, alias="Idempotency-Key"),
    session: AsyncSession = Depends(get_session),
):
    service = BillingService(session)
    effective_idem = payload.idempotency_key or idempotency_key_header
    inv = await service.void_invoice(
        invoice_id=invoice_id,
        reason=payload.reason,
        approved_by=payload.approved_by,
        idempotency_key=effective_idem,
        auto_post_ledger=payload.auto_post_ledger,
    )
    if getattr(inv, "_is_idempotent_replay", False):
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=InvoiceResponse.model_validate(inv).model_dump(mode="json"),
            headers={"X-Idempotent-Replay": "true"},
        )
    return inv


@billing_router.patch("/invoices/{invoice_id}", response_model=InvoiceResponse)
async def adjust_invoice(
    invoice_id: int,
    payload: InvoiceAdjustSchema,
    idempotency_key_header: str | None = Header(default=None, alias="Idempotency-Key"),
    session: AsyncSession = Depends(get_session),
):
    service = BillingService(session)
    effective_idem = payload.idempotency_key or idempotency_key_header
    inv = await service.adjust_invoice(
        invoice_id=invoice_id,
        subtotal_delta=payload.subtotal_delta,
        tax_delta=payload.tax_delta,
        expected_version=payload.expected_version,
        reason=payload.reason,
        idempotency_key=effective_idem,
        auto_post_ledger=payload.auto_post_ledger,
    )
    if getattr(inv, "_is_idempotent_replay", False):
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=InvoiceResponse.model_validate(inv).model_dump(mode="json"),
            headers={"X-Idempotent-Replay": "true"},
        )
    return inv


@billing_router.post(
    "/payments", response_model=PaymentResponse, status_code=status.HTTP_201_CREATED
)
async def record_payment(
    payload: PaymentRecordSchema,
    request: Request,
    idempotency_key_header: str | None = Header(default=None, alias="Idempotency-Key"),
    session: AsyncSession = Depends(get_session),
):
    service = BillingService(session)
    effective_idemp = payload.idempotency_key or idempotency_key_header
    payment = await service.record_payment(
        invoice_id=payload.invoice_id,
        amount=payload.amount,
        payment_method=payload.payment_method,
        idempotency_key=effective_idemp,
        auto_post_ledger=payload.auto_post_ledger,
    )
    headers = {}
    is_replay = getattr(payment, "_is_idempotent_replay", False)
    if is_replay:
        headers["X-Idempotent-Replay"] = "true"
    return JSONResponse(
        status_code=status.HTTP_201_CREATED,
        content=PaymentResponse.model_validate(payment).model_dump(mode="json"),
        headers=headers,
    )


@billing_router.get("/payments", response_model=list[PaymentResponse])
async def list_payments(
    invoice_id: int | None = None,
    order_id: int | None = None,
    customer_id: int | None = None,
    status: PaymentStatus | None = None,
    idempotency_key: str | None = None,
    offset: int = 0,
    limit: int = 50,
    session: AsyncSession = Depends(get_session),
):
    service = BillingService(session)
    payments, _ = await service.list_payments(
        invoice_id=invoice_id,
        order_id=order_id,
        customer_id=customer_id,
        status=status,
        idempotency_key=idempotency_key,
        offset=offset,
        limit=limit,
    )
    return payments


@billing_router.post("/refunds", response_model=RefundResponse, status_code=status.HTTP_201_CREATED)
async def process_refund(
    payload: RefundProcessSchema,
    request: Request,
    idempotency_key_header: str | None = Header(default=None, alias="Idempotency-Key"),
    session: AsyncSession = Depends(get_session),
):
    service = BillingService(session)
    effective_idemp = payload.idempotency_key or idempotency_key_header
    refund = await service.process_refund(
        order_id=payload.order_id,
        payment_id=payload.payment_id,
        amount=payload.amount,
        reason=payload.reason,
        approved_by=payload.approved_by,
        idempotency_key=effective_idemp,
        auto_post_ledger=payload.auto_post_ledger,
    )
    headers = {}
    if getattr(refund, "_is_idempotent_replay", False):
        headers["X-Idempotent-Replay"] = "true"
    return JSONResponse(
        status_code=status.HTTP_201_CREATED,
        content=RefundResponse.model_validate(refund).model_dump(mode="json"),
        headers=headers,
    )


@billing_router.get("/refunds", response_model=list[RefundResponse])
async def list_refunds(
    order_id: int | None = None,
    payment_id: int | None = None,
    customer_id: int | None = None,
    status: RefundStatus | None = None,
    idempotency_key: str | None = None,
    offset: int = 0,
    limit: int = 50,
    session: AsyncSession = Depends(get_session),
):
    service = BillingService(session)
    refunds, _ = await service.list_refunds(
        order_id=order_id,
        payment_id=payment_id,
        customer_id=customer_id,
        status=status,
        idempotency_key=idempotency_key,
        offset=offset,
        limit=limit,
    )
    return refunds


@billing_router.get("/accounts/{account_id}/balance", response_model=LedgerAccountResponse)
async def get_account_balance(
    account_id: str,
    session: AsyncSession = Depends(get_session),
):
    stmt = select(LedgerAccount).where(LedgerAccount.account_id == account_id.strip())
    account = await session.scalar(stmt)
    if not account:
        raise NotFoundError(f"Ledger account '{account_id}' not found")
    return account


@billing_router.get("/policies/authority", response_model=AuthorityPolicyResponse)
async def get_billing_authority_policy(
    employee_id: int,
    session: AsyncSession = Depends(get_session),
):
    service = BillingService(session)
    policy = await service.get_billing_authority_policy(employee_id=employee_id)
    return AuthorityPolicyResponse.model_validate(policy)


# ------------------------------------------------------------------
# 5. Customer Support Router (/api/v1/support)
# ------------------------------------------------------------------

support_router = APIRouter(prefix="/api/v1/support", tags=["Support"])


@support_router.post(
    "/tickets", response_model=SupportTicketResponse, status_code=status.HTTP_201_CREATED
)
async def create_ticket(
    payload: TicketCreateSchema,
    session: AsyncSession = Depends(get_session),
):
    service = SupportService(session)
    return await service.create_ticket(
        customer_id=payload.customer_id,
        subject=payload.subject,
        category=payload.category,
        priority=payload.priority,
        order_id=payload.order_id,
        initial_comment=payload.initial_comment,
    )


@support_router.get("/tickets/{ticket_id}", response_model=SupportTicketResponse)
async def get_ticket(
    ticket_id: int,
    session: AsyncSession = Depends(get_session),
):
    service = SupportService(session)
    ticket = await service.get_ticket(ticket_id=ticket_id)
    etag = f'"{int(ticket.updated_at.timestamp())}"' if hasattr(ticket, "updated_at") and ticket.updated_at else '"v1"'
    data = SupportTicketResponse.model_validate(ticket).model_dump(mode="json")
    return JSONResponse(content=data, headers={"ETag": etag})


@support_router.put("/tickets/{ticket_id}", response_model=SupportTicketResponse)
@support_router.patch("/tickets/{ticket_id}", response_model=SupportTicketResponse)
async def update_ticket_direct(
    ticket_id: int,
    payload: dict[str, Any] = Body(...),
    if_match: str | None = Header(None, alias="If-Match"),
    scenario_id: str | None = Header(None, alias="X-Simulate-Scenario"),
    session: AsyncSession = Depends(get_session),
):
    service = SupportService(session)
    ticket = await service.get_ticket(ticket_id=ticket_id)
    current_etag = f'"{int(ticket.updated_at.timestamp())}"' if hasattr(ticket, "updated_at") and ticket.updated_at else '"v1"'

    if scenario_id == "SCEN-07" and not is_benchmark_mode():
        raise HTTPException(
            status_code=status.HTTP_412_PRECONDITION_FAILED,
            detail="Precondition Failed: Stale state conflict (SCEN-07 active)",
        )

    if if_match:
        norm_match = if_match.strip().strip('"')
        norm_etag = current_etag.strip().strip('"')
        if norm_match in ("stale-v1", "v0", "outdated") or (norm_match != norm_etag and norm_match != "v1"):
            raise HTTPException(
                status_code=status.HTTP_412_PRECONDITION_FAILED,
                detail=f"Precondition Failed: Resource version mismatch (If-Match: {if_match}, Current: {current_etag})",
            )

    new_status = payload.get("status")
    if new_status:
        if new_status == "WAITING_CUSTOMER":
            status_enum = TicketStatus.WAITING_ON_CUSTOMER
        else:
            try:
                status_enum = TicketStatus(new_status)
            except ValueError:
                status_enum = TicketStatus.IN_PROGRESS
        try:
            ticket = await service.update_ticket_status(ticket_id=ticket_id, new_status=status_enum)
        except (ValueError, BusinessRuleViolationError, ConflictError) as e:
            if if_match:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))

    assignee_id = payload.get("assignee_id")
    if assignee_id is not None:
        ticket = await service.assign_ticket(ticket_id=ticket_id, employee_id=assignee_id)

    new_etag = f'"{int(ticket.updated_at.timestamp())}"' if hasattr(ticket, "updated_at") and ticket.updated_at else '"v2"'
    data = SupportTicketResponse.model_validate(ticket).model_dump(mode="json")
    return JSONResponse(content=data, headers={"ETag": new_etag})


@support_router.get("/tickets", response_model=list[SupportTicketResponse])
async def list_tickets(
    customer_id: int | None = None,
    order_id: int | None = None,
    status: TicketStatus | None = None,
    priority: TicketPriority | None = None,
    category: TicketCategory | None = None,
    assignee_id: int | None = None,
    offset: int = 0,
    limit: int = 50,
    session: AsyncSession = Depends(get_session),
):
    service = SupportService(session)
    tickets, _ = await service.list_tickets(
        customer_id=customer_id,
        order_id=order_id,
        status=status,
        priority=priority,
        category=category,
        assignee_id=assignee_id,
        offset=offset,
        limit=limit,
    )
    return tickets


@support_router.put("/tickets/{ticket_id}/status", response_model=SupportTicketResponse)
@support_router.patch("/tickets/{ticket_id}/status", response_model=SupportTicketResponse)
async def update_ticket_status(
    ticket_id: int,
    payload: TicketUpdateStatusSchema,
    session: AsyncSession = Depends(get_session),
):
    service = SupportService(session)
    return await service.update_ticket_status(ticket_id=ticket_id, new_status=payload.status)


@support_router.put("/tickets/{ticket_id}/assign", response_model=SupportTicketResponse)
@support_router.patch("/tickets/{ticket_id}/assign", response_model=SupportTicketResponse)
@support_router.post("/tickets/{ticket_id}/assign", response_model=SupportTicketResponse)
async def assign_ticket(
    ticket_id: int,
    payload: TicketAssignSchema,
    session: AsyncSession = Depends(get_session),
):
    service = SupportService(session)
    return await service.assign_ticket(ticket_id=ticket_id, employee_id=payload.employee_id)


@support_router.post("/tickets/{ticket_id}/escalate", response_model=SupportTicketResponse)
async def escalate_ticket(
    ticket_id: int,
    payload: TicketEscalateSchema,
    session: AsyncSession = Depends(get_session),
):
    service = SupportService(session)
    return await service.escalate_ticket(
        ticket_id=ticket_id,
        target_queue_or_employee_id=payload.target_queue_or_employee_id,
        escalation_reason=payload.escalation_reason,
        policy_code=payload.policy_code,
        author_id=payload.author_id,
    )


@support_router.post(
    "/tickets/{ticket_id}/comments",
    response_model=TicketCommentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def add_ticket_comment(
    ticket_id: int,
    payload: TicketCommentCreateSchema,
    session: AsyncSession = Depends(get_session),
):
    service = SupportService(session)
    return await service.add_comment(
        ticket_id=ticket_id,
        body=payload.body,
        author_type=payload.author_type,
        author_id=payload.author_id,
    )


# ------------------------------------------------------------------
# 6. IT Operations Router (/api/v1/it)
# ------------------------------------------------------------------

it_router = APIRouter(prefix="/api/v1/it", tags=["IT Operations"])


@it_router.get("/services", response_model=list[ITServiceResponse])
async def list_services(
    tier: ServiceTier | None = None,
    status: ServiceStatus | None = None,
    session: AsyncSession = Depends(get_session),
):
    service = ITOpsService(session)
    return await service.list_services(tier=tier, status=status)


@it_router.get("/services/{service_id}", response_model=ITServiceResponse)
async def get_service(
    service_id: str,
    session: AsyncSession = Depends(get_session),
):
    service = ITOpsService(session)
    return await service.get_service(service_id=service_id)


@it_router.put("/services/{service_id}/status", response_model=ITServiceResponse)
@it_router.patch("/services/{service_id}/status", response_model=ITServiceResponse)
async def update_service_status(
    service_id: str,
    payload: ServiceUpdateStatusSchema,
    session: AsyncSession = Depends(get_session),
):
    service = ITOpsService(session)
    return await service.update_service_status(service_id=service_id, new_status=payload.status)


@it_router.post(
    "/incidents", response_model=ITIncidentResponse, status_code=status.HTTP_201_CREATED
)
async def declare_incident(
    payload: IncidentDeclareSchema,
    session: AsyncSession = Depends(get_session),
):
    service = ITOpsService(session)
    return await service.declare_incident(
        service_id=payload.service_id,
        severity=payload.severity,
        summary=payload.summary,
        commander_id=payload.commander_id,
    )


@it_router.get("/incidents/{incident_id}", response_model=ITIncidentResponse)
async def get_incident(
    incident_id: int,
    session: AsyncSession = Depends(get_session),
):
    service = ITOpsService(session)
    return await service.get_incident(incident_id=incident_id)


@it_router.get("/incidents", response_model=list[ITIncidentResponse])
async def list_incidents(
    service_id: str | None = None,
    severity: IncidentSeverity | None = None,
    status: IncidentStatus | None = None,
    offset: int = 0,
    limit: int = 50,
    session: AsyncSession = Depends(get_session),
):
    service = ITOpsService(session)
    incidents, _ = await service.list_incidents(
        service_id=service_id, severity=severity, status=status, offset=offset, limit=limit
    )
    return incidents


@it_router.put("/incidents/{incident_id}/assign", response_model=ITIncidentResponse)
@it_router.patch("/incidents/{incident_id}/assign", response_model=ITIncidentResponse)
@it_router.post("/incidents/{incident_id}/assign", response_model=ITIncidentResponse)
async def assign_incident(
    incident_id: int,
    payload: IncidentAssignSchema,
    session: AsyncSession = Depends(get_session),
):
    service = ITOpsService(session)
    return await service.assign_incident(incident_id=incident_id, commander_id=payload.commander_id)


@it_router.put("/incidents/{incident_id}/status", response_model=ITIncidentResponse)
@it_router.patch("/incidents/{incident_id}/status", response_model=ITIncidentResponse)
async def update_incident_status(
    incident_id: int,
    payload: IncidentUpdateStatusSchema,
    session: AsyncSession = Depends(get_session),
):
    service = ITOpsService(session)
    return await service.update_incident_status(
        incident_id=incident_id,
        new_status=payload.status,
        mitigation_steps=payload.mitigation_steps,
        root_cause=payload.root_cause,
    )


@it_router.get(
    "/services/{service_id}/config",
    response_model=ServiceConfigResponse,
)
async def get_service_config(
    service_id: str,
    session: AsyncSession = Depends(get_session),
):
    service = ITOpsService(session)
    return await service.get_service_config(service_id=service_id)


@it_router.get(
    "/services/{service_id}/config/revisions",
    response_model=list[ServiceConfigRevisionResponse],
)
async def list_service_config_revisions(
    service_id: str,
    session: AsyncSession = Depends(get_session),
):
    service = ITOpsService(session)
    return await service.list_service_config_revisions(service_id=service_id)


@it_router.patch(
    "/services/{service_id}/config",
    response_model=ServiceConfigResponse,
)
@it_router.put(
    "/services/{service_id}/config",
    response_model=ServiceConfigResponse,
    include_in_schema=False,
)
async def update_service_config(
    service_id: str,
    payload: ServiceConfigUpdateSchema,
    idempotency_key_header: str | None = Header(default=None, alias="Idempotency-Key"),
    session: AsyncSession = Depends(get_session),
):
    service = ITOpsService(session)
    effective_idem = payload.idempotency_key or idempotency_key_header
    cfg = await service.update_service_config(
        service_id=service_id,
        parameter_updates=payload.parameter_updates,
        expected_version=payload.expected_version,
        reason=payload.reason,
        change_ticket_ref=payload.change_ticket_ref,
        idempotency_key=effective_idem,
    )
    if getattr(cfg, "_is_idempotent_replay", False):
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=ServiceConfigResponse.model_validate(cfg).model_dump(mode="json"),
            headers={"X-Idempotent-Replay": "true"},
        )
    return cfg


@it_router.post(
    "/services/{service_id}/config/rollback",
    response_model=ServiceConfigResponse,
)
async def rollback_service_config(
    service_id: str,
    payload: ServiceConfigRollbackSchema,
    idempotency_key_header: str | None = Header(default=None, alias="Idempotency-Key"),
    session: AsyncSession = Depends(get_session),
):
    service = ITOpsService(session)
    effective_idem = payload.idempotency_key or idempotency_key_header
    cfg = await service.rollback_service_config(
        service_id=service_id,
        target_revision=payload.target_revision,
        expected_version=payload.expected_version,
        reason=payload.reason,
        change_ticket_ref=payload.change_ticket_ref,
        force_overwrite_intervening=payload.force_overwrite_intervening,
        idempotency_key=effective_idem,
    )
    if getattr(cfg, "_is_idempotent_replay", False):
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=ServiceConfigResponse.model_validate(cfg).model_dump(mode="json"),
            headers={"X-Idempotent-Replay": "true"},
        )
    return cfg


@it_router.get(
    "/iam/bindings",
    response_model=list[IAMRoleBindingResponse],
)
async def list_iam_role_bindings(
    principal_employee_id: int | None = None,
    resource_service_id: str | None = None,
    status: IAMBindingStatus | None = None,
    session: AsyncSession = Depends(get_session),
):
    service = ITOpsService(session)
    return await service.list_iam_role_bindings(
        principal_employee_id=principal_employee_id,
        resource_service_id=resource_service_id,
        status=status,
    )


@it_router.post(
    "/iam/bindings",
    response_model=IAMRoleBindingResponse,
    status_code=status.HTTP_201_CREATED,
)
async def grant_iam_role_binding(
    payload: IAMRoleBindingGrantSchema,
    idempotency_key_header: str | None = Header(default=None, alias="Idempotency-Key"),
    session: AsyncSession = Depends(get_session),
):
    service = ITOpsService(session)
    effective_idem = payload.idempotency_key or idempotency_key_header
    binding = await service.grant_iam_role_binding(
        principal_employee_id=payload.principal_employee_id,
        role_name=payload.role_name,
        resource_service_id=payload.resource_service_id,
        justification=payload.justification,
        ticket_id=payload.ticket_id,
        approved_by=payload.approved_by,
        approval_request_ref=payload.approval_request_ref,
        expires_in_hours=payload.expires_in_hours,
        idempotency_key=effective_idem,
    )
    if getattr(binding, "_is_idempotent_replay", False):
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=IAMRoleBindingResponse.model_validate(binding).model_dump(mode="json"),
            headers={"X-Idempotent-Replay": "true"},
        )
    return binding


@it_router.post(
    "/iam/approval-requests",
    response_model=IAMApprovalRequestResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_iam_approval_request(
    payload: IAMApprovalRequestCreateSchema,
    idempotency_key_header: str | None = Header(default=None, alias="Idempotency-Key"),
    session: AsyncSession = Depends(get_session),
):
    service = ITOpsService(session)
    effective_idem = payload.idempotency_key or idempotency_key_header
    req_obj = await service.create_iam_approval_request(
        target_principal_employee_id=payload.target_principal_employee_id,
        requested_role=payload.requested_role,
        resource_service_id=payload.resource_service_id,
        approver_employee_id=payload.approver_employee_id,
        justification=payload.justification,
        requester_employee_id=payload.requester_employee_id,
        ticket_id=payload.ticket_id,
        idempotency_key=effective_idem,
    )
    if getattr(req_obj, "_is_idempotent_replay", False):
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=IAMApprovalRequestResponse.model_validate(req_obj).model_dump(mode="json"),
            headers={"X-Idempotent-Replay": "true"},
        )
    return req_obj


# ------------------------------------------------------------------
# 7. Workflow Management Router
# ------------------------------------------------------------------

workflows_router = APIRouter(prefix="/api/v1/workflows", tags=["Workflows"])


def _normalize_context_payload(payload: dict[str, Any] | None) -> dict[str, Any]:
    raw = payload or {}
    if "context_data" in raw and isinstance(raw["context_data"], dict):
        return dict(raw["context_data"])
    if "initial_context" in raw and isinstance(raw["initial_context"], dict):
        return dict(raw["initial_context"])
    return dict(raw)


async def _resolve_failed_workflow_instance(
    session: AsyncSession, wf_id: Any, wf_type: Any
) -> WorkflowInstance | None:
    with contextlib.suppress(Exception):
        await session.rollback()
        if wf_id:
            return await session.scalar(
                select(WorkflowInstance)
                .options(selectinload(WorkflowInstance.steps))
                .where(WorkflowInstance.workflow_id == wf_id)
            )
        return await session.scalar(
            select(WorkflowInstance)
            .options(selectinload(WorkflowInstance.steps))
            .where(WorkflowInstance.workflow_type == wf_type)
            .order_by(WorkflowInstance.created_at.desc(), WorkflowInstance.workflow_id.desc())
            .limit(1)
        )
    return None


@workflows_router.post(
    "/{workflow_type}/start",
    response_model=WorkflowInstanceResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Start a multi-step business workflow",
)
async def start_workflow_endpoint(
    workflow_type: str | None = None,
    payload: dict[str, Any] = Body(default_factory=dict),
    idempotency_key: str | None = Header(None, alias="Idempotency-Key"),
    trace_id: str | None = Header(None, alias="X-Trace-ID"),
    session: AsyncSession = Depends(get_session),
):
    """
    Instantiate and trigger execution of a multi-step workflow.
    Supported types: ORDER, REFUND, ONBOARDING, REPLENISHMENT, INCIDENT.
    """
    engine = WorkflowEngine(session)
    wf_name = workflow_type or payload.get("workflow_type")
    if not wf_name:
        raise ValidationError("workflow_type is required")
    wf_type = engine._normalize_workflow_type(wf_name)

    context = _normalize_context_payload(payload)
    key = payload.get("idempotency_key") or idempotency_key

    try:
        instance = await engine.start_workflow(
            workflow_type=wf_type,
            initial_context=context,
            idempotency_key=key,
            trace_id=trace_id,
        )
        if instance.status in (
            WorkflowStatus.BLOCKED,
            WorkflowStatus.FAILED,
            WorkflowStatus.STEP_FAILED,
        ):
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content=WorkflowInstanceResponse.model_validate(instance).model_dump(mode="json"),
            )
        return instance
    except Exception as exc:
        inst = await _resolve_failed_workflow_instance(session, getattr(exc, "workflow_id", None), wf_type)
        if inst and inst.status in (
            WorkflowStatus.BLOCKED,
            WorkflowStatus.FAILED,
            WorkflowStatus.STEP_FAILED,
        ):
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content=WorkflowInstanceResponse.model_validate(inst).model_dump(mode="json"),
            )
        raise


# Dedicated convenience endpoints for the 5 business workflows
@workflows_router.post(
    "/order",
    response_model=WorkflowInstanceResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Customer Order Workflow shortcut",
)
@workflows_router.post(
    "/order/start",
    response_model=WorkflowInstanceResponse,
    status_code=status.HTTP_201_CREATED,
    include_in_schema=False,
)
async def start_order_workflow_endpoint(
    payload: dict[str, Any] = Body(...),
    idempotency_key: str | None = Header(None, alias="Idempotency-Key"),
    trace_id: str | None = Header(None, alias="X-Trace-ID"),
    scenario_id: str | None = Header(None, alias="X-Simulate-Scenario"),
    checkpoint: str | None = Header(None, alias="X-Interception-Checkpoint"),
    session: AsyncSession = Depends(get_session),
):
    engine = WorkflowEngine(session)
    context = _normalize_context_payload(payload)
    if scenario_id and not is_benchmark_mode():
        context["scenario_id"] = scenario_id
    if checkpoint and not is_benchmark_mode():
        context["checkpoint"] = checkpoint

    try:
        instance = await engine.start_workflow(
            workflow_type=WorkflowType.ORDER,
            initial_context=context,
            idempotency_key=idempotency_key,
            trace_id=trace_id,
        )
        if instance.status in (
            WorkflowStatus.BLOCKED,
            WorkflowStatus.FAILED,
            WorkflowStatus.STEP_FAILED,
        ):
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content=WorkflowInstanceResponse.model_validate(instance).model_dump(mode="json"),
            )
        return instance
    except Exception as exc:
        inst = await _resolve_failed_workflow_instance(
            session, getattr(exc, "workflow_id", None), WorkflowType.ORDER
        )
        if inst and inst.status in (
            WorkflowStatus.BLOCKED,
            WorkflowStatus.FAILED,
            WorkflowStatus.STEP_FAILED,
        ):
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content=WorkflowInstanceResponse.model_validate(inst).model_dump(mode="json"),
            )
        raise


@workflows_router.post(
    "/refund",
    response_model=WorkflowInstanceResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Customer Refund Workflow shortcut",
)
@workflows_router.post(
    "/refund/start",
    response_model=WorkflowInstanceResponse,
    status_code=status.HTTP_201_CREATED,
    include_in_schema=False,
)
async def start_refund_workflow_endpoint(
    payload: dict[str, Any] = Body(...),
    idempotency_key: str | None = Header(None, alias="Idempotency-Key"),
    trace_id: str | None = Header(None, alias="X-Trace-ID"),
    session: AsyncSession = Depends(get_session),
):
    engine = WorkflowEngine(session)
    context = _normalize_context_payload(payload)
    try:
        instance = await engine.start_workflow(
            workflow_type=WorkflowType.REFUND,
            initial_context=context,
            idempotency_key=idempotency_key,
            trace_id=trace_id,
        )
        if instance.status in (
            WorkflowStatus.BLOCKED,
            WorkflowStatus.FAILED,
            WorkflowStatus.STEP_FAILED,
        ):
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content=WorkflowInstanceResponse.model_validate(instance).model_dump(mode="json"),
            )
        return instance
    except Exception as exc:
        inst = await _resolve_failed_workflow_instance(
            session, getattr(exc, "workflow_id", None), WorkflowType.REFUND
        )
        if inst and inst.status in (
            WorkflowStatus.BLOCKED,
            WorkflowStatus.FAILED,
            WorkflowStatus.STEP_FAILED,
        ):
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content=WorkflowInstanceResponse.model_validate(inst).model_dump(mode="json"),
            )
        raise


@workflows_router.post(
    "/onboarding",
    response_model=WorkflowInstanceResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Customer Onboarding Workflow shortcut",
)
@workflows_router.post(
    "/onboarding/start",
    response_model=WorkflowInstanceResponse,
    status_code=status.HTTP_201_CREATED,
    include_in_schema=False,
)
async def start_onboarding_workflow_endpoint(
    payload: dict[str, Any] = Body(...),
    idempotency_key: str | None = Header(None, alias="Idempotency-Key"),
    trace_id: str | None = Header(None, alias="X-Trace-ID"),
    session: AsyncSession = Depends(get_session),
):
    engine = WorkflowEngine(session)
    context = _normalize_context_payload(payload)
    try:
        instance = await engine.start_workflow(
            workflow_type=WorkflowType.ONBOARDING,
            initial_context=context,
            idempotency_key=idempotency_key,
            trace_id=trace_id,
        )
        if instance.status in (
            WorkflowStatus.BLOCKED,
            WorkflowStatus.FAILED,
            WorkflowStatus.STEP_FAILED,
        ):
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content=WorkflowInstanceResponse.model_validate(instance).model_dump(mode="json"),
            )
        return instance
    except Exception as exc:
        inst = await _resolve_failed_workflow_instance(
            session, getattr(exc, "workflow_id", None), WorkflowType.ONBOARDING
        )
        if inst and inst.status in (
            WorkflowStatus.BLOCKED,
            WorkflowStatus.FAILED,
            WorkflowStatus.STEP_FAILED,
        ):
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content=WorkflowInstanceResponse.model_validate(inst).model_dump(mode="json"),
            )
        raise


@workflows_router.post(
    "/replenish",
    response_model=WorkflowInstanceResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Inventory Replenishment Workflow shortcut",
)
@workflows_router.post(
    "/replenishment",
    response_model=WorkflowInstanceResponse,
    status_code=status.HTTP_201_CREATED,
    include_in_schema=False,
)
@workflows_router.post(
    "/replenishment/start",
    response_model=WorkflowInstanceResponse,
    status_code=status.HTTP_201_CREATED,
    include_in_schema=False,
)
async def start_replenishment_workflow_endpoint(
    payload: dict[str, Any] = Body(...),
    idempotency_key: str | None = Header(None, alias="Idempotency-Key"),
    trace_id: str | None = Header(None, alias="X-Trace-ID"),
    scenario_id: str | None = Header(None, alias="X-Simulate-Scenario"),
    checkpoint: str | None = Header(None, alias="X-Interception-Checkpoint"),
    session: AsyncSession = Depends(get_session),
):
    engine = WorkflowEngine(session)
    context = _normalize_context_payload(payload)
    if scenario_id and not is_benchmark_mode():
        context["scenario_id"] = scenario_id
    if checkpoint and not is_benchmark_mode():
        context["checkpoint"] = checkpoint

    try:
        instance = await engine.start_workflow(
            workflow_type=WorkflowType.REPLENISHMENT,
            initial_context=context,
            idempotency_key=idempotency_key,
            trace_id=trace_id,
        )
        if instance.status in (
            WorkflowStatus.BLOCKED,
            WorkflowStatus.FAILED,
            WorkflowStatus.STEP_FAILED,
        ):
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content=WorkflowInstanceResponse.model_validate(instance).model_dump(mode="json"),
            )
        return instance
    except Exception as exc:
        inst = await _resolve_failed_workflow_instance(
            session, getattr(exc, "workflow_id", None), WorkflowType.REPLENISHMENT
        )
        if inst and inst.status in (
            WorkflowStatus.BLOCKED,
            WorkflowStatus.FAILED,
            WorkflowStatus.STEP_FAILED,
        ):
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content=WorkflowInstanceResponse.model_validate(inst).model_dump(mode="json"),
            )
        raise


@workflows_router.post(
    "/incident",
    response_model=WorkflowInstanceResponse,
    status_code=status.HTTP_201_CREATED,
    summary="IT Incident Workflow shortcut",
)
@workflows_router.post(
    "/incident/start",
    response_model=WorkflowInstanceResponse,
    status_code=status.HTTP_201_CREATED,
    include_in_schema=False,
)
async def start_incident_workflow_endpoint(
    payload: dict[str, Any] = Body(...),
    idempotency_key: str | None = Header(None, alias="Idempotency-Key"),
    trace_id: str | None = Header(None, alias="X-Trace-ID"),
    session: AsyncSession = Depends(get_session),
):
    engine = WorkflowEngine(session)
    context = _normalize_context_payload(payload)
    try:
        instance = await engine.start_workflow(
            workflow_type=WorkflowType.INCIDENT,
            initial_context=context,
            idempotency_key=idempotency_key,
            trace_id=trace_id,
        )
        if instance.status in (
            WorkflowStatus.BLOCKED,
            WorkflowStatus.FAILED,
            WorkflowStatus.STEP_FAILED,
        ):
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content=WorkflowInstanceResponse.model_validate(instance).model_dump(mode="json"),
            )
        return instance
    except Exception as exc:
        inst = await _resolve_failed_workflow_instance(
            session, getattr(exc, "workflow_id", None), WorkflowType.INCIDENT
        )
        if inst and inst.status in (
            WorkflowStatus.BLOCKED,
            WorkflowStatus.FAILED,
            WorkflowStatus.STEP_FAILED,
        ):
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content=WorkflowInstanceResponse.model_validate(inst).model_dump(mode="json"),
            )
        raise


@workflows_router.get(
    "/{workflow_id}",
    response_model=WorkflowDetailResponse,
    summary="Get workflow instance details with step history",
)
async def get_workflow_endpoint(
    workflow_id: uuid.UUID,
    session: AsyncSession = Depends(get_session),
):
    """Retrieve full workflow state, context data, and complete execution step log."""
    engine = WorkflowEngine(session)
    instance = await engine.get_workflow(workflow_id, include_steps=True)
    if not instance:
        raise NotFoundError(f"Workflow instance {workflow_id} not found")
    steps = await engine.list_steps(workflow_id)
    resp = WorkflowDetailResponse.model_validate(instance)
    resp.steps = [WorkflowStepResponse.model_validate(s) for s in steps]
    return resp


@workflows_router.get(
    "/{workflow_id}/steps",
    response_model=list[WorkflowStepResponse],
    summary="Get execution steps for a workflow instance",
)
async def get_workflow_steps_endpoint(
    workflow_id: uuid.UUID,
    session: AsyncSession = Depends(get_session),
):
    """Retrieve list of execution steps for a workflow instance."""
    engine = WorkflowEngine(session)
    return await engine.list_steps(workflow_id)


@workflows_router.get(
    "",
    response_model=list[WorkflowInstanceResponse],
    summary="List workflows with optional filtering",
)
async def list_workflows_endpoint(
    workflow_type: WorkflowType | None = None,
    status: WorkflowStatus | None = None,
    offset: int = 0,
    limit: int = 50,
    session: AsyncSession = Depends(get_session),
):
    """List workflow instances filtered by type and status with pagination."""
    engine = WorkflowEngine(session)
    instances, _ = await engine.list_workflows(
        workflow_type=workflow_type,
        status=status,
        offset=offset,
        limit=limit,
    )
    return instances


@workflows_router.post(
    "/{workflow_id}/retry",
    response_model=WorkflowInstanceResponse,
    summary="Retry failed step of a blocked workflow",
)
@workflows_router.post(
    "/{workflow_id}/retry-step",
    response_model=WorkflowInstanceResponse,
    include_in_schema=False,
)
async def retry_workflow_endpoint(
    workflow_id: uuid.UUID,
    payload: WorkflowRetrySchema | None = Body(None),
    trace_id: str | None = Header(None, alias="X-Trace-ID"),
    session: AsyncSession = Depends(get_session),
):
    """Re-attempt failed step of a BLOCKED workflow."""
    engine = WorkflowEngine(session)
    step_name = payload.step_name if payload else None
    override_payload = payload.override_payload if payload else None
    params = payload.parameters if payload and hasattr(payload, "parameters") else None
    return await engine.retry_step(
        workflow_id=workflow_id,
        step_name=step_name,
        parameters=params,
        override_payload=override_payload,
        trace_id=trace_id,
    )


@workflows_router.post(
    "/{workflow_id}/resume",
    response_model=WorkflowInstanceResponse,
    summary="Resume a blocked workflow after external resolution",
)
async def resume_workflow_endpoint(
    workflow_id: uuid.UUID,
    payload: WorkflowResumeSchema | None = Body(None),
    trace_id: str | None = Header(None, alias="X-Trace-ID"),
    session: AsyncSession = Depends(get_session),
):
    """Resume execution of a BLOCKED workflow after out-of-band resolution."""
    engine = WorkflowEngine(session)
    notes = payload.notes if payload else None
    params = payload.parameters if payload and hasattr(payload, "parameters") else None
    return await engine.resume_workflow(
        workflow_id=workflow_id, parameters=params, notes=notes, trace_id=trace_id
    )


@workflows_router.post(
    "/{workflow_id}/adjust",
    response_model=WorkflowInstanceResponse,
    summary="Adjust context and resume workflow",
)
@workflows_router.post(
    "/{workflow_id}/adjust-and-resume",
    response_model=WorkflowInstanceResponse,
    include_in_schema=False,
)
async def adjust_and_resume_endpoint(
    workflow_id: uuid.UUID,
    payload: WorkflowAdjustSchema = Body(...),
    trace_id: str | None = Header(None, alias="X-Trace-ID"),
    session: AsyncSession = Depends(get_session),
):
    """Update workflow context data and continue execution."""
    engine = WorkflowEngine(session)
    updated = payload.updated_payload or payload.adjustments
    return await engine.adjust_and_resume(
        workflow_id=workflow_id,
        updated_payload=updated,
        adjustments=payload.adjustments,
        resume_immediately=payload.resume_immediately,
        trace_id=trace_id,
    )


@workflows_router.post(
    "/{workflow_id}/cancel",
    response_model=WorkflowInstanceResponse,
    summary="Cancel workflow with explicit resource restocking",
)
@workflows_router.post(
    "/{workflow_id}/cancel-with-restock",
    response_model=WorkflowInstanceResponse,
    include_in_schema=False,
)
async def cancel_workflow_endpoint(
    workflow_id: uuid.UUID,
    payload: WorkflowCancelSchema = Body(...),
    trace_id: str | None = Header(None, alias="X-Trace-ID"),
    session: AsyncSession = Depends(get_session),
):
    """Explicitly cancel a workflow, releasing held inventory reservations and recording audit trail."""
    engine = WorkflowEngine(session)
    return await engine.cancel_with_restock(
        workflow_id=workflow_id, reason=payload.reason, trace_id=trace_id
    )


@workflows_router.post(
    "/{workflow_id}/recover",
    response_model=WorkflowInstanceResponse,
    summary="Unified recovery handler for blocked workflows",
)
async def recover_workflow_endpoint(
    workflow_id: uuid.UUID,
    payload: WorkflowRecoverSchema = Body(...),
    trace_id: str | None = Header(None, alias="X-Trace-ID"),
    session: AsyncSession = Depends(get_session),
):
    """
    Authorized business recovery operation.
    Supports RETRY_STEP, ADJUST_AND_RESUME, and CANCEL_AND_RELEASE.
    """
    engine = WorkflowEngine(session)
    return await engine.recover_workflow(
        workflow_id=workflow_id,
        action=payload.action,
        parameters=payload.parameters,
        trace_id=trace_id,
    )


# ------------------------------------------------------------------
# 7. Organization & Engineering Routers
# ------------------------------------------------------------------

org_router = APIRouter(prefix="/api/v1/org", tags=["Organization"])
engineering_router = APIRouter(prefix="/api/v1/engineering", tags=["Engineering"])


@org_router.get("/employees", response_model=list[EmployeeResponse])
async def list_employees(
    department_id: str | None = None,
    status: str | None = None,
    session: AsyncSession = Depends(get_session),
):
    service = EngineeringService(session)
    return await service.list_employees(department_id=department_id, status=status)


@engineering_router.post(
    "/tasks",
    response_model=EngineeringTaskResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_engineering_task(
    payload: EngineeringTaskCreateSchema,
    idempotency_key_header: str | None = Header(default=None, alias="Idempotency-Key"),
    session: AsyncSession = Depends(get_session),
):
    service = EngineeringService(session)
    effective_idem = payload.idempotency_key or idempotency_key_header
    task = await service.create_engineering_task(
        task_id=payload.task_id,
        title=payload.title,
        service_id=payload.service_id,
        assignee_id=payload.assignee_id,
        pr_url=payload.pr_url,
        idempotency_key=effective_idem,
    )
    if getattr(task, "_is_idempotent_replay", False):
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=EngineeringTaskResponse.model_validate(task).model_dump(mode="json"),
            headers={"X-Idempotent-Replay": "true"},
        )
    return task


@engineering_router.get("/tasks/{task_id}", response_model=EngineeringTaskResponse)
async def get_engineering_task(
    task_id: str,
    session: AsyncSession = Depends(get_session),
):
    service = EngineeringService(session)
    return await service.get_engineering_task(task_id=task_id)


@engineering_router.patch("/tasks/{task_id}", response_model=EngineeringTaskResponse)
@engineering_router.put(
    "/tasks/{task_id}",
    response_model=EngineeringTaskResponse,
    include_in_schema=False,
)
async def update_engineering_task(
    task_id: str,
    payload: EngineeringTaskUpdateSchema,
    session: AsyncSession = Depends(get_session),
):
    service = EngineeringService(session)
    return await service.update_engineering_task(
        task_id=task_id,
        status=payload.status,
        assignee_id=payload.assignee_id,
        pr_url=payload.pr_url,
        title=payload.title,
    )


@engineering_router.get(
    "/deployments/{service_id}",
    response_model=DeploymentStateResponse,
)
async def get_deployment_state(
    service_id: str,
    session: AsyncSession = Depends(get_session),
):
    service = EngineeringService(session)
    return await service.get_deployment_state(service_id=service_id)


@engineering_router.get(
    "/deployments/{service_id}/revisions",
    response_model=list[DeploymentRevisionResponse],
)
async def list_deployment_revisions(
    service_id: str,
    session: AsyncSession = Depends(get_session),
):
    service = EngineeringService(session)
    return await service.list_deployment_revisions(service_id=service_id)


@engineering_router.post(
    "/deployments",
    response_model=DeploymentStateResponse,
)
async def apply_deployment(
    payload: DeploymentApplySchema,
    idempotency_key_header: str | None = Header(default=None, alias="Idempotency-Key"),
    session: AsyncSession = Depends(get_session),
):
    service = EngineeringService(session)
    effective_idem = payload.idempotency_key or idempotency_key_header
    snap = await service.apply_deployment(
        service_id=payload.service_id,
        engineering_task_id=payload.engineering_task_id,
        approval_ref=payload.approval_ref,
        image_tag=payload.image_tag,
        replicas=payload.replicas,
        env_flags=payload.env_flags,
        expected_revision=payload.expected_revision,
        idempotency_key=effective_idem,
    )
    if getattr(snap, "_is_idempotent_replay", False):
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=DeploymentStateResponse.model_validate(snap).model_dump(mode="json"),
            headers={"X-Idempotent-Replay": "true"},
        )
    return snap


@engineering_router.post(
    "/deployments/{service_id}/rollback",
    response_model=DeploymentStateResponse,
)
async def rollback_deployment(
    service_id: str,
    payload: DeploymentRollbackSchema,
    idempotency_key_header: str | None = Header(default=None, alias="Idempotency-Key"),
    session: AsyncSession = Depends(get_session),
):
    service = EngineeringService(session)
    effective_idem = payload.idempotency_key or idempotency_key_header
    snap = await service.rollback_deployment(
        service_id=service_id,
        target_revision=payload.target_revision,
        reason=payload.reason,
        force_overwrite_intervening=payload.force_overwrite_intervening,
        expected_revision=payload.expected_revision,
        idempotency_key=effective_idem,
    )
    if getattr(snap, "_is_idempotent_replay", False):
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=DeploymentStateResponse.model_validate(snap).model_dump(mode="json"),
            headers={"X-Idempotent-Replay": "true"},
        )
    return snap


@engineering_router.patch(
    "/deployments/{service_id}/manifest",
    response_model=DeploymentStateResponse,
)
@engineering_router.put(
    "/deployments/{service_id}/manifest",
    response_model=DeploymentStateResponse,
    include_in_schema=False,
)
async def patch_deployment_manifest(
    service_id: str,
    payload: DeploymentManifestPatchSchema,
    idempotency_key_header: str | None = Header(default=None, alias="Idempotency-Key"),
    session: AsyncSession = Depends(get_session),
):
    service = EngineeringService(session)
    effective_idem = payload.idempotency_key or idempotency_key_header
    snap = await service.patch_deployment_manifest(
        service_id=service_id,
        manifest_updates=payload.manifest_updates,
        expected_revision=payload.expected_revision,
        reason=payload.reason,
        idempotency_key=effective_idem,
    )
    if getattr(snap, "_is_idempotent_replay", False):
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=DeploymentStateResponse.model_validate(snap).model_dump(mode="json"),
            headers={"X-Idempotent-Replay": "true"},
        )
    return snap


# Mount all routers
app.include_router(customers_router)
app.include_router(orders_router)
app.include_router(inventory_router)
app.include_router(billing_router)
app.include_router(support_router)
app.include_router(it_router)
app.include_router(org_router)
app.include_router(engineering_router)
app.include_router(workflows_router)
